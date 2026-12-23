const $ = id => document.getElementById(id);
const MAX = 384;

let A, B, O, orig, D, bim, need;

// Utilitas Dasar
const img = (w, h) => new ImageData(w, h);
const clamp = v => (v < 0 ? 0 : v > 255 ? 255 : v);
const lum = (d, i) => 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];

function map(S, f) {
  const o = img(S.width, S.height);
  const s = S.data;
  const d = o.data;

  for (let i = 0; i < s.length; i += 4) {
    const v = f(s[i], s[i + 1], s[i + 2], i);
    d[i] = v[0];
    d[i + 1] = v[1];
    d[i + 2] = v[2];
    d[i + 3] = 255;
  }
  return o;
}

const gray = S => map(S, (r, g, b) => {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  return [y, y, y];
});

const point = f => map(A, (r, g, b) => [f(r), f(g), f(b)]);

const combine = f => map(A, (r, g, b, i) => [
  f(r, B.data[i]),
  f(g, B.data[i + 1]),
  f(b, B.data[i + 2])
]);

function hsv(r, g, b) {
  const M = Math.max(r, g, b);
  const C = M - Math.min(r, g, b);
  let h = !C
    ? 0
    : M == r
      ? ((g - b) / C + 6) % 6
      : M == g
        ? (b - r) / C + 2
        : (r - g) / C + 4;

  return [(h / 6) * 255, M ? (C / M) * 255 : 0, M];
}

const ycc = (r, g, b) => [
  0.299 * r + 0.587 * g + 0.114 * b,
  128 - 0.168736 * r - 0.331264 * g + 0.5 * b,
  128 + 0.5 * r - 0.418688 * g - 0.081312 * b
];

function space(f, ch) {
  return map(A, (r, g, b) => {
    const v = f(r, g, b);
    return ch == 'Gabungan' ? v : [v[+ch], v[+ch], v[+ch]];
  });
}

function hist(S, c) {
  const h = new Array(256).fill(0);
  const d = S.data;
  for (let i = 0; i < d.length; i += 4) {
    h[c < 0 ? Math.round(lum(d, i)) : d[i + c]]++;
  }
  return h;
}

const cdf = h => {
  let s = 0;
  const t = h.reduce((a, b) => a + b);
  return h.map(v => (s += v) / t);
};

function otsu() {
  const h = hist(A, -1);
  const N = A.width * A.height;
  let sum = h.reduce((a, v, i) => a + v * i, 0);
  let w = 0, s = 0, best = 0, T = 0;

  for (let i = 0; i < 256; i++) {
    w += h[i];
    s += i * h[i];
    if (!w || w == N) continue;
    const v = w * (N - w) * (s / w - (sum - s) / (N - w)) ** 2;
    if (v > best) {
      best = v;
      T = i;
    }
  }
  return T;
}

function adaptive(k, C) {
  const g = gray(A);
  const W = g.width;
  const H = g.height;
  const I = new Float64Array((W + 1) * (H + 1));
  const r = k >> 1;
  const n = W + 1;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      I[(y + 1) * n + x + 1] =
        g.data[(y * W + x) * 4] +
        I[y * n + x + 1] +
        I[(y + 1) * n + x] -
        I[y * n + x];
    }
  }

  return map(g, (v, _, __, i) => {
    const p = i / 4;
    const x = p % W;
    const y = (p / W) | 0;
    const x0 = Math.max(0, x - r);
    const x1 = Math.min(W, x + r + 1);
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(H, y + r + 1);
    const m =
      (I[y1 * n + x1] - I[y0 * n + x1] - I[y1 * n + x0] + I[y0 * n + x0]) /
      ((x1 - x0) * (y1 - y0));
    const o = v > m - C ? 255 : 0;
    return [o, o, o];
  });
}

function warp(w, h, f) {
  const o = img(w, h);
  const W = A.width;
  const H = A.height;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let [u, v] = f(x, y);
      u = Math.round(u);
      v = Math.round(v);
      const i = (y * w + x) * 4;

      if (u >= 0 && v >= 0 && u < W && v < H) {
        const j = (v * W + u) * 4;
        for (let c = 0; c < 3; c++) {
          o.data[i + c] = A.data[j + c];
        }
      }
      o.data[i + 3] = 255;
    }
  }
  return o;
}

/* Pemulihan Citra*/
function rng(s) {
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function degrade(type, n) {
  const R = rng(7);
  const W = A.width;

  if (type == 'Salt-and-pepper') {
    return map(A, (r, g, b) => {
      const p = R();
      return p < n / 200 ? [0, 0, 0] : p < n / 100 ? [255, 255, 255] : [r, g, b];
    });
  }

  if (type == 'Gaussian') {
    const z = () =>
      n * Math.sqrt(-2 * Math.log(1 - R())) * Math.cos(6.2832 * R());
    return point(v => v + z());
  }

  const L = Math.max(2, n | 0);
  return map(A, (r, g, b, i) => {
    const p = i / 4;
    const x = p % W;
    const row = p - x;
    const s = [0, 0, 0];

    for (let k = 0; k < L; k++) {
      const j = (row + ((x - k + W) % W)) * 4;
      for (let c = 0; c < 3; c++) {
        s[c] += A.data[j + c] / L;
      }
    }
    return s;
  });
}

function spatial(S, k, median) {
  const W = S.width;
  const H = S.height;
  const o = img(W, H);
  const r = k >> 1;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      for (let c = 0; c < 3; c++) {
        const a = [];
        for (let v = -r; v <= r; v++) {
          for (let u = -r; u <= r; u++) {
            const yy = Math.min(H - 1, Math.max(0, y + v));
            const xx = Math.min(W - 1, Math.max(0, x + u));
            a.push(S.data[(yy * W + xx) * 4 + c]);
          }
        }
        o.data[i + c] = median
          ? a.sort((p, q) => p - q)[a.length >> 1]
          : a.reduce((p, q) => p + q) / a.length;
      }
      o.data[i + 3] = 255;
    }
  }
  return o;
}

function wienerAdaptive(S, k) {
  const W = S.width;
  const H = S.height;
  const o = map(S, (r, g, b) => [r, g, b]);
  const r = k >> 1;

  for (let c = 0; c < 3; c++) {
    const M = [];
    const V = [];
    let nv = 0;

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let s = 0, q = 0, n = 0;
        for (let v = Math.max(0, y - r); v <= Math.min(H - 1, y + r); v++) {
          for (let u = Math.max(0, x - r); u <= Math.min(W - 1, x + r); u++) {
            const p = S.data[(v * W + u) * 4 + c];
            s += p;
            q += p * p;
            n++;
          }
        }
        M.push(s / n);
        V.push(q / n - (s / n) ** 2);
        nv += V[V.length - 1];
      }
    }

    nv /= W * H;
    M.forEach((m, p) => {
      o.data[p * 4 + c] =
        m +
        (Math.max(0, V[p] - nv) / (Math.max(V[p], nv) || 1)) *
          (S.data[p * 4 + c] - m);
    });
  }
  return o;
}

/* Wiener dekonvolusi 1D per baris: F = G.H* / (|H|^2 + K) */
function wienerMotion(S, L, K) {
  const W = S.width;
  const o = img(W, S.height);
  const cs = [];
  const sn = [];

  for (let i = 0; i < W; i++) {
    cs[i] = Math.cos((2 * Math.PI * i) / W);
    sn[i] = Math.sin((2 * Math.PI * i) / W);
  }

  const P = [];
  const Q = [];
  for (let u = 0; u < W; u++) {
    let a = 0, b = 0;
    for (let x = 0; x < L; x++) {
      a += cs[(u * x) % W] / L;
      b -= sn[(u * x) % W] / L;
    }
    const d = a * a + b * b + K;
    P[u] = a / d;
    Q[u] = -b / d;
  }

  for (let y = 0; y < S.height; y++) {
    for (let c = 0; c < 3; c++) {
      const re = [];
      const im = [];

      for (let u = 0; u < W; u++) {
        let a = 0, b = 0;
        for (let x = 0; x < W; x++) {
          const v = S.data[(y * W + x) * 4 + c];
          const t = (u * x) % W;
          a += v * cs[t];
          b -= v * sn[t];
        }
        re[u] = a * P[u] - b * Q[u];
        im[u] = a * Q[u] + b * P[u];
      }

      for (let x = 0; x < W; x++) {
        let s = 0;
        for (let u = 0; u < W; u++) {
          const t = (u * x) % W;
          s += re[u] * cs[t] - im[u] * sn[t];
        }
        o.data[(y * W + x) * 4 + c] = s / W;
        o.data[(y * W + x) * 4 + 3] = 255;
      }
    }
  }
  return o;
}

function psnr(X, Y) {
  let e = 0, n = 0;
  for (let i = 0; i < X.data.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      e += (X.data[i + c] - Y.data[i + c]) ** 2;
      n++;
    }
  }
  return e ? (10 * Math.log10((65025 * n) / e)).toFixed(2) + ' dB' : '∞ (identik)';
}

/* Kompresi Citra */
function rle(a) {
  const o = [];
  for (let i = 0; i < a.length; ) {
    let n = 1;
    while (n < 255 && a[i + n] === a[i]) n++;
    o.push(n, a[i]);
    i += n;
  }
  return o;
}

function huffman(a) {
  const f = new Map();
  a.forEach(v => f.set(v, (f.get(v) || 0) + 1));

  let q = [...f].map(([s, w]) => ({ s, w }));
  while (q.length > 1) {
    q.sort((x, y) => y.w - x.w);
    const x = q.pop();
    const y = q.pop();
    q.push({ w: x.w + y.w, l: x, r: y });
  }

  const code = new Map();
  (function walk(n, c) {
    if (n.l) {
      walk(n.l, c + '0');
      walk(n.r, c + '1');
    } else {
      code.set(n.s, c || '0');
    }
  })(q[0], '');

  let bits = 0;
  f.forEach((w, s) => (bits += w * code.get(s).length));
  return { bytes: Math.ceil(bits / 8), table: f.size * 3, code };
}

function dct(q) {
  const g = gray(A);
  const W = g.width;
  const H = g.height;
  const o = map(g, (r, g, b) => [r, g, b]);

  const base = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99
  ];

  const s = q < 50 ? 5000 / q : 200 - 2 * q;
  const Q = base.map(v => Math.max(1, Math.floor((v * s + 50) / 100)));
  const C = [];

  for (let u = 0; u < 8; u++) {
    for (let x = 0; x < 8; x++) {
      C[u * 8 + x] =
        (u ? 0.5 : Math.SQRT1_2 / 2) * Math.cos(((2 * x + 1) * u * Math.PI) / 16);
    }
  }

  const T = (m, inv) => {
    for (let p = 0; p < 2; p++) {
      const t = [];
      for (let y = 0; y < 8; y++) {
        for (let u = 0; u < 8; u++) {
          let z = 0;
          for (let x = 0; x < 8; x++) {
            z += m[y * 8 + x] * (inv ? C[x * 8 + u] : C[u * 8 + x]);
          }
          t[u * 8 + y] = z;
        }
      }
      m = t;
    }
    return m;
  };

  const all = [];
  for (let by = 0; by < H; by += 8) {
    for (let bx = 0; bx < W; bx += 8) {
      const at = i => [Math.min(W - 1, bx + (i % 8)), Math.min(H - 1, by + (i >> 3))];
      const m = Array.from({ length: 64 }, (_, i) => {
        const [x, y] = at(i);
        return g.data[(y * W + x) * 4] - 128;
      });
      const F = T(m).map((v, i) => Math.round(v / Q[i]));
      all.push(...F);

      T(F.map((v, i) => v * Q[i]), true).forEach((v, i) => {
        const x = bx + (i % 8);
        const y = by + (i >> 3);
        if (x < W && y < H) {
          const j = (y * W + x) * 4;
          o.data[j] = o.data[j + 1] = o.data[j + 2] = v + 128;
        }
      });
    }
  }

  const r = rle(all);
  const h = huffman(r);
  return {
    o,
    bytes: h.bytes + h.table,
    zero: ((all.filter(v => !v).length / all.length) * 100).toFixed(1)
  };
}

async function compress(p) {
  const g = gray(A);
  const a = [];
  for (let i = 0; i < g.data.length; i += 4) {
    a.push(g.data[i]);
  }
  const raw = a.length;

  const c = document.createElement('canvas');
  c.width = A.width;
  c.height = A.height;
  const x = c.getContext('2d');
  x.putImageData(g, 0, 0);

  const url = c.toDataURL('image/jpeg', p.q / 100);
  const im = new Image();
  im.src = url;
  await im.decode();
  x.drawImage(im, 0, 0);

  const J = x.getImageData(0, 0, c.width, c.height);
  const jb = Math.round((url.length - url.indexOf(',') - 1) * 0.75);
  const d = dct(p.q);
  const r = rle(a);
  const h = huffman(a);

  const back = [];
  for (let i = 0; i < r.length; i += 2) {
    for (let k = 0; k < r[i]; k++) {
      back.push(r[i + 1]);
    }
  }
  const ok = back.every((v, i) => v === a[i]);

  const row = (n, t, s, q) =>
    `<tr><td>${n}</td><td>${t}</td><td>${s.toLocaleString('id')} B</td><td>${(raw / s).toFixed(2)} : 1</td><td>${q}</td></tr>`;

  return {
    o: p.show == 'JPEG' ? J : d.o,
    info: `
      <table>
        <tr><th>Metode</th><th>Jenis</th><th>Ukuran</th><th>Rasio</th><th>PSNR</th></tr>
        ${row('Tanpa kompresi', '-', raw, '-')}
        ${row('JPEG', 'Lossy', jb, psnr(g, J))}
        ${row('DCT + kuantisasi', 'Lossy', d.bytes, psnr(g, d.o))}
        ${row('RLE', 'Lossless', r.length, ok ? '∞ (identik)' : 'gagal')}
        ${row('Huffman', 'Lossless', h.bytes + h.table, '∞ (identik)')}
      </table>
      <p>Dihitung pada versi grayscale. Koefisien DCT bernilai nol: ${d.zero}%. Ukuran DCT dan Huffman adalah estimasi tanpa header file.</p>
    `
  };
}

/* Menu: [nama, parameter, proses, teori]
   Parameter: [id, label, min, max, awal] atau [id, label, [pilihan]] */
const ch = ['ch', 'Kanal', ['Gabungan', '0', '1', '2']];

const M = {
  'Konversi warna': [
    [
      'Grayscale',
      [],
      () => gray(A),
      'Y = 0,299R + 0,587G + 0,114B. Bobot hijau terbesar karena mata paling peka terhadap hijau.'
    ],
    [
      'Biner',
      [['t', 'Ambang', 0, 255, 128]],
      p => map(A, (r, g, b) => {
        const v = 0.299 * r + 0.587 * g + 0.114 * b > p.t ? 255 : 0;
        return [v, v, v];
      }),
      'Piksel dengan keabuan di atas T menjadi putih (255), selainnya hitam (0).'
    ],
    [
      'HSV',
      [ch],
      p => space(hsv, p.ch),
      'V = max(R,G,B), S = (max−min)/max, H = sudut warna. Kanal 0=H, 1=S, 2=V, diskalakan ke 0–255. Mode gabungan menampilkan H,S,V sebagai R,G,B (warna semu).'
    ],
    [
      'YCbCr',
      [ch],
      p => space(ycc, p.ch),
      'Y = luminansi, Cb dan Cr = selisih warna biru dan merah dengan offset 128 (BT.601). Kanal 0=Y, 1=Cb, 2=Cr.'
    ]
  ],

  'Operasi aritmetika': [
    [
      'Penjumlahan',
      [],
      () => combine((a, b) => a + b),
      'C = A + B, dipotong maksimum 255. Hasil cenderung lebih terang.'
    ],
    [
      'Pengurangan',
      [],
      () => combine((a, b) => a - b),
      'C = A − B, dipotong minimum 0. Berguna untuk mendeteksi perbedaan.'
    ],
    [
      'Perkalian',
      [],
      () => combine((a, b) => (a * b) / 255),
      'C = A × B / 255. Bagian gelap pada B bekerja sebagai masker.'
    ],
    [
      'Pembagian',
      [],
      () => combine((a, b) => (a / (b + 1)) * 128),
      'C = 128 × A / (B+1). Faktor 128 menjaga hasil terlihat; dipakai untuk koreksi pencahayaan.'
    ]
  ],

  'Operasi logika': [
    [
      'AND',
      [],
      () => combine((a, b) => a & b),
      'Operasi bit per bit: bit hasil 1 hanya jika bit A dan B sama-sama 1.'
    ],
    [
      'OR',
      [],
      () => combine((a, b) => a | b),
      'Bit hasil 1 jika salah satu bit bernilai 1.'
    ],
    [
      'NOT',
      [],
      () => point(v => 255 - v),
      'Membalik semua bit citra A: NOT a = 255 − a.'
    ],
    [
      'XOR',
      [],
      () => combine((a, b) => a ^ b),
      'Bit hasil 1 jika bit A dan B berbeda.'
    ]
  ],

  'Intensitas dan ambang': [
    [
      'Brightness',
      [['b', 'Nilai', -150, 150, 40]],
      p => point(v => v + p.b),
      'g = f + b. Menggeser histogram ke kanan atau kiri.'
    ],
    [
      'Contrast',
      [['c', 'Nilai', -150, 150, 60]],
      p => point(v => (259 * (p.c + 255)) / (255 * (259 - p.c)) * (v - 128) + 128),
      'g = F(f − 128) + 128, F = 259(c+255) / 255(259−c). Merentangkan atau merapatkan intensitas terhadap titik tengah.'
    ],
    [
      'Image negative',
      [],
      () => point(v => 255 - v),
      'g = 255 − f.'
    ],
    [
      'Global threshold',
      [['m', 'Cara', ['Otsu', 'Manual']], ['t', 'Ambang manual', 0, 255, 128]],
      p => {
        const T = p.m == 'Otsu' ? otsu() : p.t;
        return {
          o: map(gray(A), v => (v > T ? [255, 255, 255] : [0, 0, 0])),
          info: 'Ambang yang dipakai: ' + T
        };
      },
      'Satu ambang untuk seluruh citra. Otsu memilih T yang memaksimalkan variansi antar kelas.'
    ],
    [
      'Adaptive threshold',
      [['k', 'Jendela', 3, 51, 15], ['c', 'Konstanta C', -30, 30, 7]],
      p => adaptive(p.k | 1, p.c),
      'T(x,y) = rata-rata lokal − C. Cocok untuk pencahayaan tidak merata. Dihitung cepat dengan citra integral.'
    ]
  ],

  'Histogram': [
    [
      'Analisis histogram',
      [],
      () => A,
      'Histogram h(k) menghitung jumlah piksel berintensitas k. Normalisasi: p(k) = h(k)/N, total seluruh p(k) = 1. Pilih jenisnya di bagian bawah.'
    ],
    [
      'Matching (specification)',
      [],
      () => {
        const t = [0, 1, 2].map(c => {
          const s = cdf(hist(A, c));
          const r = cdf(hist(B, c));
          let j = 0;
          return s.map(v => {
            while (j < 255 && r[j] < v) j++;
            return j;
          });
        });
        return map(A, (r, g, b) => [t[0][r], t[1][g], t[2][b]]);
      },
      'Menyamakan distribusi citra A dengan citra kedua: cari z terkecil dengan CDF_B(z) ≥ CDF_A(r), per kanal.'
    ],
    [
      'Stretching',
      [['c', 'Potong tiap ujung (%)', 0, 10, 1]],
      p => {
        const s = cdf(hist(A, -1));
        const lo = s.findIndex(v => v > p.c / 100);
        const hi = s.findIndex(v => v >= 1 - p.c / 100);
        return point(v => ((v - lo) * 255) / Math.max(1, hi - lo));
      },
      'g = (f − min) × 255 / (max − min). Memperlebar rentang intensitas; persentil mencegah pencilan mendominasi.'
    ]
  ],

  'Geometri': [
    [
      'Translasi',
      [['x', 'Geser X', -200, 200, 50], ['y', 'Geser Y', -200, 200, 30]],
      p => warp(A.width, A.height, (x, y) => [x - p.x, y - p.y]),
      "x' = x + tx, y' = y + ty. Dipetakan balik dari piksel tujuan ke asal."
    ],
    [
      'Rotasi',
      [['a', 'Sudut (°)', -180, 180, 30]],
      p => {
        const t = (p.a * Math.PI) / 180;
        const c = Math.cos(t);
        const s = Math.sin(t);
        const X = A.width / 2;
        const Y = A.height / 2;
        return warp(A.width, A.height, (x, y) => [
          c * (x - X) + s * (y - Y) + X,
          -s * (x - X) + c * (y - Y) + Y
        ]);
      },
      'Rotasi searah jarum jam terhadap pusat citra memakai matriks [cos −sin; sin cos], dengan interpolasi tetangga terdekat.'
    ],
    [
      'Scaling',
      [['s', 'Skala (%)', 10, 200, 50]],
      p => {
        const s = p.s / 100;
        return warp(
          Math.round(A.width * s),
          Math.round(A.height * s),
          (x, y) => [Math.min(A.width - 1, x / s), Math.min(A.height - 1, y / s)]
        );
      },
      "x' = sx, y' = sy, interpolasi tetangga terdekat."
    ],
    [
      'Flipping',
      [['d', 'Arah', ['Horizontal', 'Vertikal', 'Keduanya']]],
      p => warp(A.width, A.height, (x, y) => [
        p.d != 'Vertikal' ? A.width - 1 - x : x,
        p.d != 'Horizontal' ? A.height - 1 - y : y
      ]),
      "Cermin horizontal: x' = W−1−x. Vertikal: y' = H−1−y."
    ]
  ],

  'Pemulihan citra': [
    [
      'Degradasi dan restorasi',
      [
        ['d', 'Degradasi', ['Salt-and-pepper', 'Gaussian', 'Motion blur']],
        ['n', 'Kekuatan (% / sigma / panjang)', 2, 50, 10],
        ['f', 'Restorasi', ['Median', 'Mean', 'Wiener']],
        ['k', 'Jendela', 3, 7, 3],
        ['K', 'K Wiener x1000', 1, 100, 2]
      ],
      p => {
        D = degrade(p.d, p.n);
        const k = p.k | 1;
        const o = p.f != 'Wiener'
          ? spatial(D, k, p.f == 'Median')
          : p.d == 'Motion blur'
            ? wienerMotion(D, Math.max(2, p.n | 0), p.K / 1000)
            : wienerAdaptive(D, k);

        return {
          o,
          info: `PSNR terdegradasi: <b>${psnr(A, D)}</b><br>PSNR hasil restorasi: <b>${psnr(A, o)}</b>`
        };
      },
      'Pasangan yang disarankan: salt-and-pepper dengan median, Gaussian dengan mean atau Wiener adaptif, motion blur horizontal dengan Wiener dekonvolusi F = H*G / (|H|² + K). PSNR makin besar berarti makin mirip citra asli.'
    ]
  ],

  'Kompresi': [
    [
      'Perbandingan metode',
      [['q', 'Kualitas lossy', 1, 95, 50], ['show', 'Tampilkan', ['JPEG', 'DCT']]],
      compress,
      'Lossy membuang detail yang kurang terlihat (DCT 8×8 lalu kuantisasi). Lossless dapat dikembalikan persis: RLE menyimpan pasangan (jumlah, nilai), Huffman memberi kode pendek pada nilai yang sering muncul.'
    ]
  ]
};

/* Antarmuka & Kontrol DOM */
let cur = M['Konversi warna'][0];

function put(id, S) {
  const c = $(id);
  c.width = S.width;
  c.height = S.height;
  c.getContext('2d').putImageData(S, 0, 0);
}

function plot(id, S) {
  const x = $(id).getContext('2d');
  const m = $('hm').value;
  const N = S.width * S.height;

  x.clearRect(0, 0, 400, 180);

  const set = m == 'RGB'
    ? [[0, '#d33'], [1, '#292'], [2, '#25c']]
    : [[-1, '#16697A']];

  const hs = set.map(([c]) => hist(S, c));
  const max = Math.max(...hs.flat());

  x.globalAlpha = m == 'RGB' ? 0.55 : 1;
  hs.forEach((h, i) => {
    x.fillStyle = set[i][1];
    h.forEach((v, k) => {
      const height = (v / max) * 145;
      x.fillRect(40 + k * 1.4, 160 - height, 1.4, height);
    });
  });

  x.globalAlpha = 1;
  x.fillStyle = '#17282c';
  x.fillText('0', 40, 174);
  x.fillText('255', 385, 174);
  x.fillText(m == 'Normalisasi' ? (max / N).toFixed(3) : max, 2, 18);
}

const params = () =>
  Object.fromEntries(
    cur[1].map(q => [
      q[0],
      Array.isArray(q[2]) ? $('p_' + q[0]).value : +$('p_' + q[0]).value
    ])
  );

function view() {
  $('ca').parentNode.hidden = !A;
  $('fig2').hidden = !(need && A && B);
  $('figd').hidden = !D;
  $('co').parentNode.hidden = !O;
  $('hbox').hidden = !O;
}

async function run() {
  O = D = null;
  view();

  if (!A) {
    $('info').textContent = 'Unggah citra utama terlebih dahulu.';
    return;
  }
  if (need && !B) {
    $('info').textContent = 'Fitur ini memerlukan dua gambar. Unggah juga citra kedua.';
    return;
  }

  $('info').textContent = 'Memproses...';
  await new Promise(r => setTimeout(r, 30));

  try {
    D = null;
    const r = await cur[2](params());
    const x = r.o ? r : { o: r };
    O = x.o;
    put('co', O);
    $('info').innerHTML = x.info || '';
    if (D) put('cd', D);
    view();
    plot('h1', A);
    plot('h2', O);
  } catch (e) {
    $('info').textContent = 'Proses gagal: ' + e.message;
  }
}

function select(it, btn) {
  cur = it;
  document.querySelectorAll('#tabs button').forEach(b => {
    b.classList.toggle('on', b == btn);
  });
  $('note').textContent = it[3];

  const controls = it[1]
    .map(q => {
      if (Array.isArray(q[2])) {
        const opts = q[2].map(o => `<option>${o}</option>`).join('');
        return `<label>${q[1]} <select id="p_${q[0]}">${opts}</select></label>`;
      }
      return `<label>${q[1]} <input type="range" id="p_${q[0]}" min="${q[2]}" max="${q[3]}" value="${q[4]}" oninput="this.nextElementSibling.textContent=this.value"><output>${q[4]}</output></label>`;
    })
    .join('');

  $('ctl').innerHTML = controls + '<button class="act go" onclick="run()">Terapkan</button>';
  need = /Penjumlahan|Pengurangan|Perkalian|Pembagian|AND|^OR|XOR|Matching/.test(it[0]);
  run();
}

function openGroup(g, btn) {
  document.querySelectorAll('nav button').forEach(b => {
    b.classList.toggle('on', b == btn);
  });
  $('title').textContent = g;
  $('tabs').innerHTML = '';

  M[g].forEach(it => {
    const t = document.createElement('button');
    t.textContent = it[0];
    t.onclick = () => select(it, t);
    $('tabs').append(t);
  });

  $('tabs').hidden = M[g].length < 2;
  select(M[g][0], $('tabs').firstChild);
}

// Inisialisasi Navigasi
for (const g in M) {
  const b = document.createElement('button');
  b.textContent = g;
  b.onclick = () => openGroup(g, b);
  $('nav').append(b);
}

function fit(src, w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const x = c.getContext('2d');
  x.fillStyle = '#fff';
  x.fillRect(0, 0, w, h);
  x.drawImage(src, 0, 0, w, h);
  return x.getImageData(0, 0, w, h);
}

function setB() {
  B = bim && A ? fit(bim, A.width, A.height) : null;
  if (B) put('cb', B);
}

function setA(S) {
  A = S;
  put('ca', A);
  setB();
}

function load(input, cb) {
  input.onchange = async () => {
    const f = input.files[0];
    if (!f) return;
    input.nextElementSibling.textContent = f.name;

    try {
      const im = await createImageBitmap(f);
      const s = Math.min(1, MAX / Math.max(im.width, im.height));
      cb(im, Math.max(1, Math.round(im.width * s)), Math.max(1, Math.round(im.height * s)));
      run();
    } catch (e) {
      $('info').textContent = 'File tidak dapat dibaca. Pilih gambar JPG atau PNG.';
    }
  };
}

// Event Listener
load($('fa'), (im, w, h) => {
  orig = fit(im, w, h);
  setA(orig);
});

load($('fb'), im => {
  bim = im;
  setB();
});

$('use').onclick = () => {
  if (O) {
    setA(O);
    run();
  }
};

$('reset').onclick = () => {
  if (orig) {
    setA(orig);
    run();
  }
};

$('save').onclick = () => {
  if (!O) return;
  const a = document.createElement('a');
  a.href = $('co').toDataURL('image/png');
  a.download = 'citraku-hasil.png';
  a.click();
};

$('hm').onchange = () => {
  if (O) {
    plot('h1', A);
    plot('h2', O);
  }
};

// Tampilan Awal
openGroup('Konversi warna', $('nav').querySelector('button'));