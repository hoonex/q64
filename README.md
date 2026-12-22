# Q64 — Next-Generation 64-Color Optical Matrix Codec & Web Studio

**Live Studio:** https://hoonex.github.io/q64/

**Q64** is a 100% offline optical 2D matrix format designed to shatter the 2.95 KB single-frame ceiling of standard QR codes (ISO/IEC 18004) and go beyond prior high-capacity color codes (HCCB, HCC2D, JAB Code, Cimbar).

## Core Technical Stack
1. **Toe-Stabilized Perceptual Optical Constellations + Gray Coding** (`Q8` / `Q16` / `Q32` / `Q64`, 3–6 bits/cell)
   - Avoids Oklab's near-black singularity under spotlight glare while preserving Bayer-weighted perceptual uniformity.
   - `Q64` uses an exact 3D Gray-coded 4×4×4 optical QAM lattice so adjacent color shifts cause only 1-bit errors.
2. **Distributed 2×3 Local Micro-Pilot Calibration + Sub-Pixel Micro-Mesh**
   - Embeds `[Black, White, MidGray, Red, Green, Blue]` calibration anchors across the grid (<2% overhead).
   - Uses glare-aware 1D bisection gamma estimation + ridge-regularized 3×4 inverse affine color matrices with damaged-pilot outlier rejection and Shepard IDW spatial interpolation.
3. **Soft-Decision LLR + Multi-Pass Soft-Erasure Reed-Solomon over GF(256)**
   - Marks glare/smudge-corrupted bytes automatically as soft erasures (`2*errors + erasures <= parity`) for up to ~1.8× burst survival over hard-decision decoders, paired with Golden-Stride 2D spatial interleaving.
4. **Dual-Redundant Protected Monochrome Header** (`RS(32, 16) + CRC-16`)
   - Auto-locks grid size (`48×48` to `256×256`) and 0°/90°/180°/270° rotation via integral-image adaptive thresholding and 4-corner projective homography.
5. **Adaptive Best-of-3 Compression** (`Raw` vs `Deflate-9` vs `Shared Token Dictionary + Deflate-9`) + structured file envelope (supports embedding entire offline HTML5 apps, images, JSON, and documents).
6. **Automatic GF(256) Rateless RLNC Fountain Stream**
   - Streams arbitrarily large files as animated Q64 droplets decoded by incremental GF(256) Gaussian elimination despite heavy packet loss or mid-stream camera join.

## Development & Verification
```bash
npm install
npm test      # Automated codec, stress-channel, and Fountain Stream tests
npm run dev   # Start Q64 Studio at http://localhost:5174
npm run build # Production TypeScript check & Vite bundle
```
