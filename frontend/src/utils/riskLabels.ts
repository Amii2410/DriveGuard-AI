export interface IngestionSourceOption {
  id: string | number;
  label: string;
  shortLabel: string;
  type: string;
  description: string;
  isWebcam: boolean;
}

export const INGESTION_SOURCES: IngestionSourceOption[] = [
  {
    id: 0,
    label: 'Live Webcam (Device 0)',
    shortLabel: 'Webcam',
    type: 'Physical Camera',
    description: 'Real-time cabin monitoring from your primary webcam.',
    isWebcam: true,
  },
  {
    id: 'data/raw/yawdd/1-FemaleNoGlasses-Normal.avi',
    label: 'YawDD: Normal Driving',
    shortLabel: 'Normal Clip',
    type: 'Recorded Benchmark',
    description: 'Baseline attentive driving sequence (419 frames).',
    isWebcam: false,
  },
  {
    id: 'data/raw/yawdd/1-FemaleNoGlasses-Yawning.avi',
    label: 'YawDD: Yawn & Fatigue',
    shortLabel: 'Yawning Clip',
    type: 'Recorded Benchmark',
    description: 'Sustained yawning fatigue sequence (387 frames).',
    isWebcam: false,
  },
  {
    id: 'data/raw/yawdd/1-FemaleNoGlasses-Talking.avi',
    label: 'YawDD: Talking / Dynamic',
    shortLabel: 'Talking Clip',
    type: 'Recorded Benchmark',
    description: 'Conversational speech and head motion (560 frames).',
    isWebcam: false,
  },
];

export interface ReasonDescription {
  title: string;
  detail: string;
}

const REASON_META: Record<string, ReasonDescription> = {
  sustained_eye_closure: {
    title: 'Sustained Eye Closure',
    detail: 'Eyes remained closed >= 0.50s (microsleep risk).',
  },
  prolonged_head_deviation: {
    title: 'Prolonged Head Deviation',
    detail: 'Head turned away from road posture >= 1.00s.',
  },
  head_deviation_warning: {
    title: 'Head Orientation Shifted',
    detail: 'Head pitch or yaw exceeded threshold >= 0.50s.',
  },
  high_perclos: {
    title: 'Critical Eye Closure Rate',
    detail: 'Sliding-window PERCLOS reached >= 30%.',
  },
  elevated_perclos: {
    title: 'Elevated Eye Closure Rate',
    detail: 'Sliding-window PERCLOS reached >= 15%.',
  },
  yawning: {
    title: 'Sustained Yawn Detected',
    detail: 'Wide mouth opening persisted >= 0.67s.',
  },
  face_lost_warning: {
    title: 'Face Not Visible',
    detail: 'Driver face lost from view for >= 1.50s.',
  },
  face_lost_high_risk: {
    title: 'Prolonged Face Loss',
    detail: 'Driver face lost from view for >= 3.00s.',
  },
};

export function formatReasonMeta(reason: string): ReasonDescription {
  const key = reason.toLowerCase();
  if (REASON_META[key]) {
    return REASON_META[key];
  }
  const readable = reason
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
  return {
    title: readable,
    detail: 'Triggered by deterministic temporal safety rules.',
  };
}

export function formatElapsedDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds) || seconds < 0) {
    return '00:00';
  }
  const totalSec = Math.floor(seconds);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  const tenths = Math.floor((seconds - totalSec) * 10);
  const mm = String(mins).padStart(2, '0');
  const ss = String(secs).padStart(2, '0');
  return seconds < 60 ? `${mm}:${ss}.${tenths}` : `${mm}:${ss}`;
}

export function formatWallClock(epochSec?: number): string {
  if (!epochSec || epochSec < 1_000_000_000) return '';
  return new Date(epochSec * 1000).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}
