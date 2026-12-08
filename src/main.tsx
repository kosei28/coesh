import "./index.css";
import { render } from "@solidjs/web";
import { App } from "./App.tsx";

const root = document.getElementById("root");
if (!root) {
  throw new Error("Root element #root not found");
}

render(() => <App />, root);
