import { describe, expect, it } from 'vitest'
import { parseScene } from './api'
import { fitRect, RequestGate, sampleTimes } from './media'

describe('original-pixel coordinates', () => {
  it('centers landscape and portrait images in the available content area', () => {
    expect(fitRect(640, 480, 800, 400)).toEqual({ width: 640 * (400 / 480), height: 400, x: (800 - 640 * (400 / 480)) / 2, y: 0 })
    expect(fitRect(480, 640, 800, 400, 2)).toEqual({ width: 600, height: 800, x: 100, y: -200 })
  })
  it('accepts half-open boundary boxes, empty detections and additive fields', () => {
    const base = { status: 'ok', width: 20, height: 10, latency_ms: 1,
      model_versions: ['other-profile'], frame: { frame_id: 0, episode_id: 'x', source: 'image' },
      detections: [], additive_profile_metadata: { x: 2 } }
    expect(parseScene(base)).toBe(base)
    const row = { bbox_xyxy_px: [0, 0, 20, 10], detector_score: .4, coarse_class: 'person',
      classifier_status: 'not_run', classifier_score: null, classifier_label: null, track_id: null, model_id: 'custom' }
    expect(parseScene({ ...base, detections: [row] }).detections).toHaveLength(1)
    expect(() => parseScene({ ...base, detections: [{ ...row, bbox_xyxy_px: [0, 0, 21, 10] }] })).toThrow()
  })
})

describe('sample scheduler and superseded requests', () => {
  it('uses stable media timestamps and excludes the end bound', () => {
    expect(sampleTimes(.25, 1.25, .25)).toEqual([.25, .5, .75, 1])
    expect(sampleTimes(0, .6, .2)).toEqual([0, .2, .4])
  })
  it('bounds frame and time budgets', () => {
    expect(() => sampleTimes(0, 60, .1)).toThrow()
    expect(() => sampleTimes(4, 3, 1)).toThrow()
    expect(() => sampleTimes(0, 61, 1)).toThrow()
  })
  it('ignores responses from a cancelled or superseded source', () => {
    const gate = new RequestGate(), old = gate.next(), active = gate.next()
    expect(old.signal.aborted).toBe(true)
    expect(gate.owns(old)).toBe(false)
    expect(gate.owns(active)).toBe(true)
    gate.cancel()
    expect(gate.owns(active)).toBe(false)
  })
})
