/**
 * Bukit dan langit di bawah hero. Dua lapis bukit yang saling tumpang tindih
 * memberi kesan lanskap terbuka, dan beberapa pelepah kecil di kaki bukit
 * mengingatkan pada barisan pohon sawit tanpa menjadi ilustrasi.
 */
export default function Bukit() {
  return (
    <div
      aria-hidden
      className="pointer-events-none absolute inset-x-0 bottom-0"
    >
      <svg
        viewBox="0 0 1440 320"
        preserveAspectRatio="none"
        className="block h-44 w-full sm:h-64"
      >
        <path
          className="bukit-belakang"
          d="M0 168 C180 96 300 60 470 104 C620 142 700 190 860 168 C1010 148 1100 74 1240 98 C1330 114 1396 152 1440 140 L1440 320 L0 320 Z"
        />
        <path
          className="bukit-depan"
          d="M0 232 C140 196 280 214 420 236 C580 262 700 250 850 222 C1010 192 1130 214 1260 238 C1350 254 1400 250 1440 244 L1440 320 L0 320 Z"
        />

        {/* Barisan pelepah: tiap batang adalah garis naik yang diakhiri lengkung daun. */}
        <g className="bukit-pelepah">
          {[
            [78, 266],
            [120, 280],
            [166, 272],
            [1126, 278],
            [1182, 264],
            [1236, 282],
          ].map(([x, y], i) => (
            <g key={i} transform={`translate(${x} ${y}) scale(0.6)`}>
              <path d="M0 0 C2 -14 2 -26 1 -40" />
              <path d="M1 -40 C-14 -44 -24 -36 -30 -26 C-18 -28 -8 -32 1 -40" />
              <path d="M1 -40 C14 -46 26 -40 32 -30 C20 -32 9 -34 1 -40" />
              <path d="M1 -34 C-10 -30 -18 -20 -20 -10 C-10 -18 -4 -26 1 -34" />
              <path d="M1 -34 C12 -30 20 -22 22 -12 C12 -20 4 -26 1 -34" />
            </g>
          ))}
        </g>
      </svg>
    </div>
  );
}
