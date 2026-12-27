import en from "../../locales/en.json";

export function App() {
  return (
    <main>
      <p role="note">{en.app.banner}</p>
      <h1>{en.app.title}</h1>
      <p>{en.app.placeholder}</p>
    </main>
  );
}
