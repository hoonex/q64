import React, { useCallback, useState } from 'react';
import { FlaskConical, Layers, Radio, ScanLine } from 'lucide-react';
import { DecodeTab } from './components/DecodeTab';
import { EncodeTab } from './components/EncodeTab';
import { StreamTab } from './components/StreamTab';
import { StressLabTab } from './components/StressLabTab';
import type { Q64EncodedFrame, RawImage } from './q64';

type StudioTab = 'encode' | 'decode' | 'stream' | 'stress';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<StudioTab>('encode');
  const [latestFrame, setLatestFrame] = useState<Q64EncodedFrame | null>(null);
  const [pendingDecodeImage, setPendingDecodeImage] = useState<RawImage | null>(null);
  const [pendingStreamFile, setPendingStreamFile] = useState<{
    bytes: Uint8Array;
    filename: string;
    mimeType: string;
  } | null>(null);

  const handleFrameReady = useCallback((frame: Q64EncodedFrame) => {
    setLatestFrame(frame);
  }, []);

  const handleSendToStressLab = useCallback((frame: Q64EncodedFrame) => {
    setLatestFrame(frame);
    setActiveTab('stress');
  }, []);

  const handleSendToDecoder = useCallback((img: RawImage) => {
    setPendingDecodeImage(img);
    setActiveTab('decode');
  }, []);

  const handleSendToStream = useCallback(
    (file: { bytes: Uint8Array; filename: string; mimeType: string }) => {
      setPendingStreamFile(file);
      setActiveTab('stream');
    },
    []
  );

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              <span style={{ background: '#f43f5e' }} />
              <span style={{ background: '#f59e0b' }} />
              <span style={{ background: '#38bdf8' }} />
              <span style={{ background: '#10b981' }} />
              <span style={{ background: '#ffffff' }} />
              <span style={{ background: '#a855f7' }} />
              <span style={{ background: '#38bdf8' }} />
              <span style={{ background: '#ec4899' }} />
              <span style={{ background: '#22c55e' }} />
            </div>
            <div>
              <div className="brand-title">
                <h1>Q64</h1>
                <span className="version-pill">OPTICAL CODEC v1.0</span>
              </div>
              <div className="brand-sub">
                64-Color 3D Gray-QAM · Local Micro-Pilot Matrix · Soft-Erasure RS · GF(256) Fountain Stream
              </div>
            </div>
          </div>

          <nav className="nav-tabs" aria-label="Q64 Studio Workspaces">
            <button
              type="button"
              className={`nav-tab ${activeTab === 'encode' ? 'active' : ''}`}
              onClick={() => setActiveTab('encode')}
            >
              <Layers size={15} />
              ENCODE
            </button>
            <button
              type="button"
              className={`nav-tab ${activeTab === 'decode' ? 'active' : ''}`}
              onClick={() => setActiveTab('decode')}
            >
              <ScanLine size={15} />
              DECODE
            </button>
            <button
              type="button"
              className={`nav-tab ${activeTab === 'stream' ? 'active' : ''}`}
              onClick={() => setActiveTab('stream')}
            >
              <Radio size={15} />
              FOUNTAIN STREAM
            </button>
            <button
              type="button"
              className={`nav-tab ${activeTab === 'stress' ? 'active' : ''}`}
              onClick={() => setActiveTab('stress')}
            >
              <FlaskConical size={15} />
              STRESS LAB
            </button>
          </nav>
        </div>
      </header>

      <main className="main-wrap">
        {activeTab === 'encode' && (
          <EncodeTab
            onFrameReady={handleFrameReady}
            onSendToStressLab={handleSendToStressLab}
            onSendToDecoder={handleSendToDecoder}
            onSendToStream={handleSendToStream}
          />
        )}
        {activeTab === 'decode' && (
          <DecodeTab
            incomingImage={pendingDecodeImage}
            onConsumeIncoming={() => setPendingDecodeImage(null)}
          />
        )}
        {activeTab === 'stream' && (
          <StreamTab
            incomingFile={pendingStreamFile}
            onConsumeIncoming={() => setPendingStreamFile(null)}
          />
        )}
        {activeTab === 'stress' && <StressLabTab sourceFrame={latestFrame} />}
      </main>

      <footer className="footer-bar">
        Q64 v1.0 · 100% Client-Side Offline Optical Engine · Zero Network Transmission · Breaks 2.95 KB QR v40 Limit by 6×–14× Single-Frame & Unlimited Fountain Stream
      </footer>
    </div>
  );
};
