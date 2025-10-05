import { defineConfig } from "vite";
import OperatorOverloading from "unplugin-op-overloading/vite";

export default defineConfig({
  plugins: [
    OperatorOverloading({
      equality: "both",
    }),
  ],
});
