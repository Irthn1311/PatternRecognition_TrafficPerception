export const MAX_REPLAY_BYTES = 64 * 1024 ** 2
export const MAX_REPLAY_FRAMES = 300

export type Segment = { episode_id: string; first_sample_index: number; reason: string }

export function fitsReplay(count: number, retained: number, incoming: number) {
  return count < MAX_REPLAY_FRAMES && incoming > 0 && retained + incoming <= MAX_REPLAY_BYTES
}
