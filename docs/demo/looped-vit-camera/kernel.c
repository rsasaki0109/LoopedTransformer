// WebAssembly SIMD kernel for vit.js: Y[n, out] = X[n, inp] Wt[inp, out] + b, with the
// weight pre-transposed to [inp, out]. Needs n % 4 == 0 and out % 8 == 0 (vit.js falls back
// to plain JS otherwise). Build: ./build_kernel.sh (clang --target=wasm32 -msimd128).
#include <wasm_simd128.h>

void linear(const float *X, int n, int inp, const float *Wt, const float *b, int out, float *Y) {
  for (int i = 0; i < n; i += 4) {
    const float *x0 = X + i * inp, *x1 = x0 + inp, *x2 = x1 + inp, *x3 = x2 + inp;
    for (int r = 0; r < out; r += 8) {
      v128_t a0, a1, a2, a3, c0, c1, c2, c3;
      if (b) {
        a0 = a1 = a2 = a3 = wasm_v128_load(b + r);
        c0 = c1 = c2 = c3 = wasm_v128_load(b + r + 4);
      } else {
        a0 = a1 = a2 = a3 = c0 = c1 = c2 = c3 = wasm_f32x4_splat(0.f);
      }
      const float *w = Wt + r;
      for (int c = 0; c < inp; c++, w += out) {
        v128_t u = wasm_v128_load(w), v = wasm_v128_load(w + 4);
        v128_t p = wasm_f32x4_splat(x0[c]), q = wasm_f32x4_splat(x1[c]);
        v128_t s = wasm_f32x4_splat(x2[c]), t = wasm_f32x4_splat(x3[c]);
        a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(p, u)); c0 = wasm_f32x4_add(c0, wasm_f32x4_mul(p, v));
        a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(q, u)); c1 = wasm_f32x4_add(c1, wasm_f32x4_mul(q, v));
        a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(s, u)); c2 = wasm_f32x4_add(c2, wasm_f32x4_mul(s, v));
        a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(t, u)); c3 = wasm_f32x4_add(c3, wasm_f32x4_mul(t, v));
      }
      float *y = Y + i * out + r;
      wasm_v128_store(y, a0); wasm_v128_store(y + 4, c0); y += out;
      wasm_v128_store(y, a1); wasm_v128_store(y + 4, c1); y += out;
      wasm_v128_store(y, a2); wasm_v128_store(y + 4, c2); y += out;
      wasm_v128_store(y, a3); wasm_v128_store(y + 4, c3);
    }
  }
}
