import {defineConfig} from 'vite';

export default defineConfig({
  esbuild: {jsx: 'automatic'},
  build: {
    outDir: '../src/depthposekit/web',
    emptyOutDir: true,
  },
});
