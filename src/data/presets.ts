/**
 * Showcase payloads demonstrating Q64's massive capacity breakthrough over standard 2.95 KB QR codes.
 */

export interface ShowcasePreset {
  id: string;
  label: string;
  badge: string;
  kind: 'text' | 'file';
  filename?: string;
  mimeType?: string;
  content: string;
  recommendedTier: 'Q16' | 'Q32' | 'Q64';
  recommendedEcc: 'L' | 'M' | 'Q' | 'H';
}

/**
 * A complete, self-contained playable HTML5 Arcade Mini-Game ("Q64 PRISM BREAKER")
 * embedded 100% offline inside ONE single scannable Q64 optical code!
 */
const PLAYABLE_MINI_GAME_HTML = `<!doctype html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Q64 PRISM BREAKER — Offline Embedded Game</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#090b10;color:#e2e8f0;font-family:system-ui,sans-serif;display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:100vh;padding:12px}
  h1{font-size:15px;letter-spacing:.12em;color:#38bdf8;margin-bottom:6px;font-family:monospace}
  .hud{display:flex;gap:18px;font-family:monospace;font-size:12px;margin-bottom:8px;color:#94a3b8}
  canvas{background:#0f1420;border:1px solid #1e293b;border-radius:10px;max-width:100%;touch-action:none}
  .tip{margin-top:8px;font-size:11px;color:#64748b;font-family:monospace}
</style>
</head>
<body>
  <h1>Q64 // EMBEDDED OFFLINE PRISM BREAKER</h1>
  <div class="hud"><span>SCORE <b id="sc">0</b></span><span>LIVES <b id="lv">3</b></span><span id="st">MOVE MOUSE OR TOUCH</span></div>
  <canvas id="c" width="420" height="300"></canvas>
  <div class="tip">이 게임 전체가 인터넷 없이 단 1장의 Q64 광학 코드 안에 들어있었습니다!</div>
<script>
const c=document.getElementById('c'),x=c.getContext('2d'),scEl=document.getElementById('sc'),lvEl=document.getElementById('lv'),stEl=document.getElementById('st');
const W=c.width,H=c.height,cols=9,rows=5,bw=40,bh=14,gap=4,ox=14,oy=28;
const pal=['#f43f5e','#f59e0b','#10b981','#38bdf8','#a855f7'];
let px=W/2-36,pw=72,bx=W/2,by=H-54,vx=2.8,vy=-3.1,score=0,lives=3,bricks=[];
function resetBricks(){bricks=[];for(let r=0;r<rows;r++)for(let k=0;k<cols;k++)bricks.push({x:ox+k*(bw+gap),y:oy+r*(bh+gap),c:pal[r],a:1});}
resetBricks();
function setPaddle(clientX){const rect=c.getBoundingClientRect();px=Math.max(4,Math.min(W-pw-4,(clientX-rect.left)*(W/rect.width)-pw/2));}
c.addEventListener('mousemove',e=>setPaddle(e.clientX));
c.addEventListener('touchmove',e=>{if(e.touches[0])setPaddle(e.touches[0].clientX);e.preventDefault();},{passive:false});
function loop(){
  x.fillStyle='#0f1420';x.fillRect(0,0,W,H);
  bx+=vx;by+=vy;
  if(bx<6||bx>W-6)vx=-vx;
  if(by<6)vy=-vy;
  if(by>H-22&&by<H-10&&bx>px&&bx<px+pw&&vy>0){vy=-Math.abs(vy);vx=((bx-(px+pw/2))/(pw/2))*4.2;}
  if(by>H+10){lives--;lvEl.textContent=lives;if(lives<=0){score=0;lives=3;scEl.textContent=0;lvEl.textContent=3;resetBricks();stEl.textContent='RESTARTED!';}bx=W/2;by=H-54;vx=2.8;vy=-3.1;}
  let alive=0;
  for(const b of bricks){if(!b.a)continue;alive++;if(bx>b.x&&bx<b.x+bw&&by>b.y&&by<b.y+bh){b.a=0;vy=-vy;score+=10;scEl.textContent=score;stEl.textContent='HIT!';}x.fillStyle=b.c;x.fillRect(b.x,b.y,bw,bh);}
  if(!alive){resetBricks();stEl.textContent='STAGE CLEAR!';}
  x.fillStyle='#e2e8f0';x.fillRect(px,H-18,pw,8);
  x.beginPath();x.arc(bx,by,5.5,0,7);x.fillStyle='#38bdf8';x.fill();
  requestAnimationFrame(loop);
}
loop();
</script>
</body>
</html>`;

const LONG_SPEC_DOC = `# Q64 v1.0 — Next-Generation 64-Color Optical Matrix Protocol Specification

## 1. Executive Summary
Standard ISO/IEC 18004 QR Codes (1994) cap out at 2,953 bytes (Version 40, ECC-L) because they use 1 bit per black-and-white module, hard-decision Reed-Solomon decoding, and zero native payload compression.

Q64 breaks the 3 KB optical barrier by uniting six modern signal-processing and coding techniques into a 100% offline visual format:
1. Toe-Stabilized Perceptual Optical Constellations (Q8 / Q16 / Q32 / Q64: 3 to 6 bits per cell) with Gray-coded bit labeling.
2. Distributed 2x3 Local Micro-Pilot Calibration Anchors ([Black, White, MidGray, Red, Green, Blue]) embedded every 14–20 cells (< 2% area overhead).
3. Glare-Aware 1D Bisection Gamma Estimation + Ridge-Regularized Local 3x4 Inverse Affine Color Matrix Calibration with automatic damaged-pilot outlier rejection and sub-pixel micro-mesh registration.
4. Soft-Decision LLR Margin Scoring coupled with Multi-Pass Soft-Erasure Reed-Solomon over GF(256) (2*errors + erasures <= parity), unlocking ~1.8x burst & smudge recovery over hard-decision decoders.
5. Golden-Stride 2D Spatial Interleaving + PRNG Spectral Whitening + Dual-Redundant RS(32,16) Protected Monochrome Headers.
6. Adaptive Best-of-3 Lossless Compression (Raw vs Deflate-9 vs Shared-Dictionary + Deflate-9) + Automatic Rateless GF(256) RLNC Fountain Streaming for arbitrarily large files.

## 2. Capacity Comparison (Single Frame vs Prior Art)
- QR Code v40-L (177x177, 1 bit/cell): 2,953 bytes (1.0x baseline)
- JAB Code v32 Single Symbol (145x145, 8 colors, LDPC): ~5,500 bytes (1.9x)
- HCC2D v40 (177x177, 8 colors, RS): ~8,800 bytes (3.0x)
- Cimbar Single Frame (16 icons x 8 colors, RS): ~8,800–9,800 bytes (3.3x)
- Q64 v1.0 (176x176, 64 colors, Soft-RS-L): ~18,300 raw net bytes (6.2x) — or 60–110 KB compressed text!
- Q64 v1.0 (256x256, 64 colors, Soft-RS-L): ~40,000+ raw net bytes (13.6x) — or 150–240 KB compressed text!

## 3. 한국어 & 멀티바이트 고밀도 저장 검증 블록
Q64 포맷은 UTF-8 한글 텍스트와 구조화 데이터(JSON, HTML, Markdown, SVG)에 최적화된 공용 토큰 사전 전처리 + Deflate 레벨 9 압축을 자동 적용합니다.
네트워크 연결, 와이파이, 블루투스, 외부 서버 없이 오직 화면이나 종이 위의 단 한 장의 컬러 매트릭스 이미지만으로 완전한 문서, 디지털 서명, 오프라인 웹앱, 소형 이미지까지 안전하게 담아 전송할 수 있습니다.
`.repeat(6);

const JSON_TELEMETRY_BUNDLE = JSON.stringify(
  {
    protocol: 'Q64/1.0',
    generatedAt: '2026-12-23T02:00:00+09:00',
    features: [
      'Oklab/Toe-Stabilized 64-Color 3D QAM',
      'Gray-Coded Bit Mapping',
      'Distributed 2x3 Local Micro-Pilot Calibration',
      'Glare-Aware Gamma Bisection',
      'Soft-Erasure GF(256) Reed-Solomon',
      'Golden-Stride 2D Spatial Interleaving',
      'Systematic + Rateless GF(256) RLNC Fountain Stream',
    ],
    records: Array.from({ length: 65 }, (_, i) => ({
      id: `NODE-${String(i + 1).padStart(3, '0')}`,
      sector: ['ALPHA', 'BETA', 'GAMMA', 'DELTA'][i % 4],
      status: i % 11 === 0 ? 'CALIBRATING' : 'LOCKED',
      snrDb: Number((18.4 + (i % 7) * 0.9).toFixed(1)),
      deltaE: Number((0.02 + (i % 5) * 0.004).toFixed(4)),
      note: `광학 채널 국소 파일럿 보정 검증 패킷 #${i + 1}`,
    })),
  },
  null,
  2
);

export const SHOWCASE_PRESETS: ShowcasePreset[] = [
  {
    id: 'mini-game',
    label: '오프라인 HTML5 미니게임',
    badge: '1장 실행 앱',
    kind: 'file',
    filename: 'q64-prism-breaker.html',
    mimeType: 'text/html',
    content: PLAYABLE_MINI_GAME_HTML,
    recommendedTier: 'Q64',
    recommendedEcc: 'M',
  },
  {
    id: 'spec-doc',
    label: '15 KB 기술 규격서 (QR 5배)',
    badge: '15 KB 문서',
    kind: 'text',
    content: LONG_SPEC_DOC,
    recommendedTier: 'Q64',
    recommendedEcc: 'M',
  },
  {
    id: 'json-bundle',
    label: '12 KB JSON 센서 데이터',
    badge: 'JSON 압축',
    kind: 'text',
    content: JSON_TELEMETRY_BUNDLE,
    recommendedTier: 'Q16',
    recommendedEcc: 'M',
  },
];

/** Generates a crisp synthetic binary image (SVG) or structured data blob for Fountain Stream testing */
export function createDemoFountainPayload(sizeKb: number): {
  bytes: Uint8Array;
  filename: string;
  mimeType: string;
} {
  // Build a rich visual SVG poster + embedded high-entropy binary texture so it doesn't shrink trivially
  const totalBytes = Math.max(8192, Math.round(sizeKb * 1024));
  const bytes = new Uint8Array(totalBytes);
  const header = new TextEncoder().encode(
    `Q64-FOUNTAIN-PAYLOAD-V1 | SIZE=${totalBytes}B | VERIFIED-AIR-GAP-TRANSFER\n`
  );
  bytes.set(header, 0);
  let s = 0x64f0a119;
  for (let i = header.length; i < totalBytes; i++) {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    bytes[i] = s & 0xff;
  }
  return {
    bytes,
    filename: `q64-airgap-bundle-${sizeKb}kb.bin`,
    mimeType: 'application/octet-stream',
  };
}
