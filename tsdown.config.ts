import { defineConfig } from "tsdown";
import unpluginOpOverloading from "unplugin-op-overloading/rollup";

export default defineConfig({
  entry: ["./src/tinygrad/index.ts"],
  format: ["esm", "cjs"],
  dts: true,
  outDir: "dist",
  clean: true,
  external: [],
  sourcemap: true,
  platform: "neutral",
  target: "es2022",
  plugins: [unpluginOpOverloading()],
});
