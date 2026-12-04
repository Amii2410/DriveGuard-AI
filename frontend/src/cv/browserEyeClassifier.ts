import type { NormalizedLandmark } from '@mediapipe/tasks-vision';
import type { CnnShadowData } from '../types';
import { LEFT_EYE_LANDMARKS_6, RIGHT_EYE_LANDMARKS_6 } from './metrics';
import wasmUrl from '../../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm?url';
import wasmModuleUrl from '../../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs?url';
import localDemoUrls from 'virtual:driveguard-local-demos';

const assets = import.meta.glob<string>('../assets/models/drive_eye_net.onnx', { eager: true, query: '?url', import: 'default' });
export const browserEyeModelUrl = assets['../assets/models/drive_eye_net.onnx'] ?? localDemoUrls.cnn;
const W = 60, H = 36, SIZE = W * H;

export class BrowserEyeClassifier {
  private canvas = document.createElement('canvas');
  private left: number | null = null;
  private right: number | null = null;
  private generation = 0;
  private busy = false;
  private lastAttempt = -Infinity;
  private lastResultAt = -Infinity;
  private result: CnnShadowData | null = null;
  private disabled = false;

  private constructor(private ort: typeof import('onnxruntime-web/wasm'), private session: import('onnxruntime-web/wasm').InferenceSession) {
    this.canvas.width = W;
    this.canvas.height = H;
  }
  static async create(url: string) {
    const ort = await import('onnxruntime-web/wasm');
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = { wasm: new URL(wasmUrl, window.location.href).href, mjs: new URL(wasmModuleUrl, window.location.href).href };
    const session = await ort.InferenceSession.create(url, { executionProviders: ['wasm'] });
    return new BrowserEyeClassifier(ort, session);
  }
  reset() {
    this.generation++;
    this.left = this.right = null;
    this.result = null;
    this.lastResultAt = -Infinity;
  }
  async dispose() {
    this.disabled = true;
    this.reset();
    await this.session.release();
  }
  private crop(video: HTMLVideoElement, landmarks: NormalizedLandmark[], indices: readonly number[]) {
    const w = video.videoWidth, h = video.videoHeight;
    const a = landmarks[indices[0]], b = landmarks[indices[3]];
    const span = Math.hypot((a.x-b.x)*w, (a.y-b.y)*h);
    if (!Number.isFinite(span) || span < 6) return null;
    let cw = Math.max(16, Math.round(span*1.7));
    if (cw % 2) cw++;
    let ch = Math.round(cw*H/W);
    if (ch % 2) ch++;
    const x = Math.round((a.x+b.x)*w/2-cw/2), y = Math.round((a.y+b.y)*h/2-ch/2);
    // Skip truncated crops rather than introducing black pixels. Canvas interpolation
    // approximates OpenCV INTER_LINEAR; browser crop parity is not claimed.
    if (x < 0 || y < 0 || x+cw > w || y+ch > h) return null;
    const ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    ctx.drawImage(video, x, y, cw, ch, 0, 0, W, H);
    const rgba = ctx.getImageData(0,0,W,H).data;
    const rgb = new Float32Array(3*SIZE);
    for (let j=0;j<SIZE;j++) for(let c=0;c<3;c++) rgb[c*SIZE+j] = rgba[4*j+c]/255;
    return rgb;
  }
  update(video: HTMLVideoElement, landmarks: NormalizedLandmark[] | null, ear: number | null, earThreshold: number, now: number): CnnShadowData | null {
    if (this.disabled || !landmarks) { this.reset(); return null; }
    if (!this.busy && now-this.lastAttempt >= 100) {
      this.lastAttempt = now;
      try {
        const left = this.crop(video, landmarks, LEFT_EYE_LANDMARKS_6);
        const right = this.crop(video, landmarks, RIGHT_EYE_LANDMARKS_6);
        const crops = [left,right].filter(v => v !== null);
        if (!crops.length) { this.reset(); return null; }
        const data = new Float32Array(crops.length*3*SIZE);
        crops.forEach((crop,i) => data.set(crop,i*3*SIZE));
        const token = this.generation;
        const start = performance.now();
        this.busy = true;
        void this.session.run({ eyes: new this.ort.Tensor('float32',data,[crops.length,3,H,W]) }).then(outputs => {
          if (this.disabled || token !== this.generation) return;
          const logits = outputs.logits.data as Float32Array;
          if (logits.length !== crops.length || !Array.from(logits).every(Number.isFinite)) throw new Error('Invalid CNN output');
          const sigmoid = (x:number) => 1/(1+Math.exp(-x));
          const l = left ? sigmoid(logits[0]) : null;
          const r = right ? sigmoid(logits[left ? 1 : 0]) : null;
          const ema = (old:number|null, p:number|null) => p === null ? null : old === null ? p : (old+p)/2;
          this.left=ema(this.left,l); this.right=ema(this.right,r);
          const mean = (a:number|null,b:number|null) => a === null ? b : b === null ? a : (a+b)/2;
          const p = mean(this.left,this.right)!;
          const agreement = ear === null ? 'PARTIAL_VISIBILITY' : p >= .4 && p <= .6 ? 'UNCERTAIN_CNN' : ear < earThreshold ? (p >= .5 ? 'AGREE_CLOSED' : 'DISAGREE_EAR_CLOSED_CNN_OPEN') : (p >= .5 ? 'DISAGREE_EAR_OPEN_CNN_CLOSED' : 'AGREE_OPEN');
          this.result = { prediction:mean(l,r),raw_left:l,raw_right:r,smooth_mean:p,confidence:2*Math.abs(p-.5),agreement,is_disagreement:agreement.startsWith('DISAGREE_'),latency_ms:performance.now()-start };
          this.lastResultAt=now;
        }).catch(err => { console.warn('Shadow CNN disabled:',err); this.disabled=true; this.reset(); }).finally(() => { this.busy=false; });
      } catch (err) { console.warn('Shadow CNN disabled:',err); this.disabled=true; this.reset(); }
    }
    return now-this.lastResultAt <= 500 ? this.result : null;
  }
}
