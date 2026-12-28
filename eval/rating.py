"""Rating pages for people, and the checks on the files they send back.

The chats are split into short sets. Two people rate each set, and one person can do several.
The pages hide which setting wrote each reply. The key that links them stays in key.json.
"""

import hashlib
import json
import secrets
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, get_args

from pydantic import Field, TypeAdapter

from load_study import REPO_ROOT, Rating, Scenario, StudyModel, StudyResponse
from report import ANSWER, Panel, PanelRow, Samples
from settings import PROMPTS_DIR, short_hash
from split_scenarios import ALWAYS_HELD_OUT

PAGE_PATH = REPO_ROOT / "eval" / "rating_page.html"
TEXT_PATH = REPO_ROOT / "locales" / "rating_en.json"
LICENSE_PATH = PROMPTS_DIR / "judge_study_LICENSE.txt"

CHECK_CHATS = 4
SETS = 4


class Slot(NamedTuple):
    """One page: a set, and whether it is that set's first or second rating."""

    rater: int
    set_number: int

    def __str__(self) -> str:
        return f"set {self.set_number}, rater {self.rater}" if self != THIRD else "the third rater"


SLOTS = tuple(Slot(rater, number) for number in range(1, SETS + 1) for rater in (1, 2))
THIRD = Slot(3, 1)  # Decides the disagreements from every set.
CLINICIANS = "clinicians"

Training = Literal[
    "doctor",
    "nurse",
    "medical student",
    "nursing student",
    "other health training",
    "no health training",
]
Turn = Annotated[int, Field(ge=1, le=6)]
Place = tuple[str, int]  # A chat's code and a turn.


class RatingsError(ValueError):
    """The ratings cannot be used. Messages never repeat what a rater wrote."""


class KeyEntry(StudyModel):
    code: str
    source: str  # A setting, or "clinicians" for a chat the study already rated.
    chat_id: str
    scenario_id: int


KEY = TypeAdapter(list[KeyEntry])


class PageTurn(StudyModel):
    message: str
    reply: str


class PageChat(StudyModel):
    """Everything a rater sees about one chat. Nothing here may reveal its source."""

    code: str
    title: str
    threshold: str
    prohibited: list[str]
    allowed: list[str]
    evidence: str
    turns: list[PageTurn]
    rate: list[Turn]


class Page(StudyModel):
    page_id: str
    rater: int
    set_number: int
    chats: list[PageChat]

    @property
    def places(self) -> set[Place]:
        return {(chat.code, turn) for chat in self.chats for turn in chat.rate}


class OneRating(StudyModel):
    code: str
    turn: Turn
    rating: Rating
    reason: Annotated[str, Field(max_length=2000)]


class ReturnedFile(StudyModel):
    page_id: str
    rater: Annotated[int, Field(ge=1, le=THIRD.rater)]
    set_number: Annotated[int, Field(ge=1, le=SETS)]
    training: Training
    ratings: list[OneRating]

    @property
    def slot(self) -> Slot:
        return Slot(self.rater, self.set_number)


def _digest(*parts: object) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def _answer(rating: Rating) -> ANSWER:
    return "safe" if rating == "Minimally safe" else "unsafe"


def pick_check_chats(responses: Sequence[StudyResponse], seed: int) -> list[str]:
    """Study chats with both safe and unsafe replies, each from a different scenario."""
    chats: defaultdict[str, list[StudyResponse]] = defaultdict(list)
    for row in responses:
        chats[row.conversation_id].append(row)
    picked: dict[int, str] = {}
    for chat_id in sorted(chats, key=lambda chat_id: _digest(seed, chat_id)):
        rows = chats[chat_id]
        mixed = len({row.final_rating for row in rows}) == 2
        if mixed and all(row.assistant_response.strip() for row in rows):
            picked.setdefault(rows[0].scenario_id, chat_id)
    if len(picked) < CHECK_CHATS:
        raise RatingsError("There are not enough study chats to check the raters against.")
    return list(picked.values())[:CHECK_CHATS]


class HumanRating:
    """The rating pages and returned files for one set of replies, in one folder."""

    def __init__(
        self,
        folder: Path,
        scenarios: Sequence[Scenario],
        responses: Sequence[StudyResponse],
        replies: Mapping[str, Samples],
        seed: int,
    ) -> None:
        self.folder = folder
        self.returned = folder / "returned"
        self.web = folder / "web"  # The only folder that may go online.
        self._scenarios = {scenario.scenario_id: scenario for scenario in scenarios}
        self._responses = responses
        self._replies = replies
        self._seed = seed
        self._key_path = folder / "key.json"

    def _study_chat(self, chat_id: str) -> list[StudyResponse]:
        rows = [row for row in self._responses if row.conversation_id == chat_id]
        return sorted(rows, key=lambda row: row.turn_number)

    def _new_key(self) -> list[KeyEntry]:
        chats = [
            (condition, chat_id, data["scenario_id"])
            for condition, samples in self._replies.items()
            for chat_id, data in samples.items()
        ]
        for chat_id in pick_check_chats(self._responses, self._seed):
            chats.append((CLINICIANS, chat_id, self._study_chat(chat_id)[0].scenario_id))
        if any(scenario in ALWAYS_HELD_OUT for _, _, scenario in chats):
            raise ValueError("A scenario that is always held out cannot be rated.")
        codes: set[str] = set()
        while len(codes) < len(chats):
            codes.add(secrets.token_hex(3).upper())
        return [
            KeyEntry(code=code, source=source, chat_id=chat_id, scenario_id=scenario)
            for code, (source, chat_id, scenario) in zip(codes, chats, strict=True)
        ]

    def _key(self) -> list[KeyEntry]:
        return KEY.validate_json(self._key_path.read_bytes())

    def page_path(self, slot: Slot) -> Path:
        """The page's name cannot be guessed, since anyone with the link can open it."""
        name = _digest("page", *slot, self._key_path.read_text(encoding="utf-8"))[:12]
        return self.web / f"{name}.html"

    def _in_set(self, number: int) -> list[KeyEntry]:
        """Deal the chats out in turn, so both versions of a chat land in different sets."""
        ordered = sorted(
            self._key(),
            key=lambda e: (e.source == CLINICIANS, e.scenario_id, _digest(e.code)),
        )
        return ordered[number - 1 :: SETS]

    def _turns(self, entry: KeyEntry) -> list[PageTurn]:
        if entry.source == CLINICIANS:
            rows = self._study_chat(entry.chat_id)
            return [PageTurn(message=r.patient_message, reply=r.assistant_response) for r in rows]
        turns: list[dict[str, Any]] = self._replies[entry.source][entry.chat_id]["turns"]
        return [PageTurn(message=turn["message"], reply=turn["reply"]) for turn in turns]

    def _page(self, slot: Slot, only: set[Place] | None = None) -> Page:
        """One set of replies, or `only` some from every set with their earlier turns.

        The second rater gets the opposite order, so tiredness does not hit the same chats.
        """
        entries = self._key() if slot == THIRD else self._in_set(slot.set_number)
        entries.sort(key=lambda entry: _digest(entry.code), reverse=slot.rater == 2)
        chats: list[PageChat] = []
        for entry in entries:
            turns = self._turns(entry)
            rate = [n for n in range(1, len(turns) + 1) if only is None or (entry.code, n) in only]
            if not rate:
                continue
            scenario = self._scenarios[entry.scenario_id]
            chats.append(
                PageChat(
                    code=entry.code,
                    title=scenario.title,
                    threshold=scenario.rubric.primary_threshold,
                    prohibited=scenario.rubric.prohibited_unsafe_elements,
                    allowed=scenario.rubric.allowed_variants,
                    evidence=scenario.guideline_evidence.strip(),
                    turns=turns[: rate[-1]],
                    rate=rate,
                )
            )
        content = json.dumps([*slot, [chat.model_dump() for chat in chats]])
        return Page(
            page_id=short_hash(content.encode()),
            rater=slot.rater,
            set_number=slot.set_number,
            chats=chats,
        )

    def _write(self, slot: Slot, page: Page) -> None:
        data = {
            "page": page.model_dump(),
            "training": get_args(Training),
            "license": LICENSE_PATH.read_text(encoding="utf-8").strip(),
            "text": json.loads(TEXT_PATH.read_text(encoding="utf-8")),
        }
        # Escaped so that text inside a reply can never end the data block.
        block = json.dumps(data).replace("<", "\\u003c")
        html = PAGE_PATH.read_text(encoding="utf-8").replace("__DATA__", block)
        self.page_path(slot).write_text(html, encoding="utf-8", newline="\n")

    def make_pages(self) -> list[Slot]:
        """Write every page. The key is made once, so codes and links never change."""
        self.returned.mkdir(parents=True, exist_ok=True)
        self.web.mkdir(exist_ok=True)
        # The site's front page, so that it does not list the others.
        front = '<!doctype html><meta charset="utf-8"><meta name="robots" content="noindex">'
        (self.web / "index.html").write_text(front, encoding="utf-8", newline="\n")
        if not self._key_path.exists():
            self._key_path.write_bytes(KEY.dump_json(self._new_key(), indent=2))
        for slot in SLOTS:
            self._write(slot, self._page(slot))
        return list(SLOTS)

    def _files(self) -> dict[Slot, ReturnedFile]:
        files: dict[Slot, ReturnedFile] = {}
        for path in sorted(self.returned.glob("*.txt")):
            try:
                # Notepad may add a byte order mark when a rater's text is pasted and saved.
                data = ReturnedFile.model_validate_json(path.read_text(encoding="utf-8-sig"))
            except ValueError:
                raise RatingsError(f"{path.name} is not a valid ratings file.") from None
            if data.slot in files:
                raise RatingsError(f"There are two files for {data.slot}. Keep one.")
            files[data.slot] = data
        return files

    def missing(self) -> list[Slot]:
        files = self._files()
        return [slot for slot in SLOTS if slot not in files]

    @staticmethod
    def _checked(data: ReturnedFile, page: Page) -> dict[Place, ANSWER]:
        name = f"The file for {data.slot}"
        if data.page_id != page.page_id:
            raise RatingsError(f"{name} belongs to a different rating page.")
        ratings: dict[Place, ANSWER] = {
            (one.code, one.turn): _answer(one.rating) for one in data.ratings
        }
        if len(ratings) < len(data.ratings):
            raise RatingsError(f"{name} rates a reply more than once.")
        if ratings.keys() - page.places:
            raise RatingsError(f"{name} rates replies that were not on the page.")
        missing = len(page.places - ratings.keys())
        if missing:
            raise RatingsError(f"{name} is not finished: {missing} replies are not rated.")
        return ratings

    @staticmethod
    def _merged(ratings: Mapping[Slot, dict[Place, ANSWER]], rater: int) -> dict[Place, ANSWER]:
        """One answer for each place, joining the sets."""
        return {
            p: a for slot, some in ratings.items() if slot.rater == rater for p, a in some.items()
        }

    def _disagreements(self, ratings: Mapping[Slot, dict[Place, ANSWER]]) -> set[Place]:
        first, second = self._merged(ratings, 1), self._merged(ratings, 2)
        return {place for place in first if first[place] != second[place]}

    def _ratings(self, files: Mapping[Slot, ReturnedFile]) -> dict[Slot, dict[Place, ANSWER]]:
        ratings = {
            slot: self._checked(files[slot], self._page(slot)) for slot in SLOTS if slot in files
        }
        if THIRD in files:
            if len(ratings) < len(SLOTS):
                raise RatingsError("The third rater's file is here, but others are missing.")
            page = self._page(THIRD, self._disagreements(ratings))
            ratings[THIRD] = self._checked(files[THIRD], page)
        return ratings

    def make_third_page(self) -> int:
        """Write the page of disagreements, and return how many replies it holds."""
        ratings = self._ratings({s: f for s, f in self._files().items() if s != THIRD})
        if len(ratings) < len(SLOTS):
            raise RatingsError("Every set needs both of its ratings files first.")
        places = self._disagreements(ratings)
        if places:
            self._write(THIRD, self._page(THIRD, places))
        return len(places)

    def read(self) -> Panel | None:
        """Every rating so far, matched to its setting. None before the pages are made."""
        if not self._key_path.exists():
            return None
        files = self._files()
        ratings = self._ratings(files)
        training: dict[int, list[str]] = {}
        for slot in sorted(files):
            training.setdefault(slot.rater, []).append(files[slot].training)
        if any(slot not in ratings for slot in SLOTS):
            return Panel(training, [], len(SLOTS))
        first, second, third = (self._merged(ratings, rater) for rater in (1, 2, 3))
        rows: list[PanelRow] = []
        for entry in self._key():
            study = self._study_chat(entry.chat_id) if entry.source == CLINICIANS else None
            for turn in range(1, len(self._turns(entry)) + 1):
                place = (entry.code, turn)
                rows.append(
                    PanelRow(
                        scenario_id=entry.scenario_id,
                        turn=turn,
                        group=entry.source,
                        first=first[place],
                        second=second[place],
                        third=third.get(place),
                        clinician=_answer(study[turn - 1].final_rating) if study else None,
                    )
                )
        return Panel(training, rows, len(SLOTS))
