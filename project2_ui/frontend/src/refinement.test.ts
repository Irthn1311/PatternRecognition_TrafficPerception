import { describe, expect, it } from 'vitest'
import { ContractError, parseRegistry, ready, runtimeKey, type Detection } from './api'
import { fineLabel, fitLabel, overlayLabel } from './Panels'
import { fitsReplay, MAX_REPLAY_BYTES, MAX_REPLAY_FRAMES } from './replay'

const sha = 'a'.repeat(64)
const roi = { status: 'ready', sha256: sha, model_id: 'official' }
const registry = { instance_id: 'api-one', sign: roi, light: roi, full_frame: {
  profile: 'installed-profile', status: 'ready', available_categories: [], model_versions: ['x'],
  models: { detector: { sha256: sha, future: true } },
} }

describe('registry and captured identity', () => {
  it.each(['missing', 'invalid'])('keeps a valid light ROI when the sign registry is %s', status => {
    const partial = parseRegistry({
      ...registry, sign: { status, sha256: null, model_id: 'sign' },
      full_frame: { ...registry.full_frame, status: 'unavailable', models: { detector: { sha256: null } } },
    })
    expect(ready({ connection: 'online', registry: partial }, 'sign')).toBe(false)
    expect(ready({ connection: 'online', registry: partial }, 'light')).toBe(true)
    expect(ready({ connection: 'offline', registry: partial }, 'light')).toBe(false)
  })
  it('accepts an unknown profile and additive fields, including omitted optional model metadata', () => {
    expect(parseRegistry(registry)).toBe(registry)
    expect(parseRegistry({ ...registry, full_frame: { ...registry.full_frame, models: undefined } }).full_frame.status).toBe('ready')
    expect(() => parseRegistry({ ...registry, light: { ...roi, status: ['ready'] } })).toThrow(ContractError)
  })
  it.each([
    { ...registry, instance_id: '' },
    { ...registry, sign: { ...roi, sha256: null } },
    { ...registry, sign: { ...roi, status: 'broken' } },
    { ...registry, full_frame: { ...registry.full_frame, profile: ' ' } },
    { ...registry, full_frame: { ...registry.full_frame, models: { detector: { sha256: 'bad' } } } },
    { ...registry, full_frame: { ...registry.full_frame, model_versions: [''] } },
  ])('distinguishes malformed registry from reachability', malformed => {
    expect(() => parseRegistry(malformed)).toThrow(ContractError)
  })
  it('differentiates new instances, profiles and model signatures', () => {
    const baseline = runtimeKey(parseRegistry(registry), 'full_frame')
    for (const next of [
      { ...registry, instance_id: 'another-api' },
      { ...registry, full_frame: { ...registry.full_frame, profile: 'changed' } },
      { ...registry, full_frame: { ...registry.full_frame, model_versions: ['y'] } },
    ]) expect(runtimeKey(parseRegistry(next), 'full_frame')).not.toBe(baseline)
  })
})

describe('replay budget and annotation presentation', () => {
  it('stops at both cache boundaries before sending another frame', () => {
    expect(fitsReplay(MAX_REPLAY_FRAMES - 1, MAX_REPLAY_BYTES - 10, 10)).toBe(true)
    expect(fitsReplay(MAX_REPLAY_FRAMES, 1, 1)).toBe(false)
    expect(fitsReplay(1, MAX_REPLAY_BYTES - 10, 11)).toBe(false)
    expect(fitsReplay(1, 0, 0)).toBe(false)
  })
  const box: Detection = { coarse_class: 'traffic_sign', bbox_xyxy_px: [0, 0, 22, 20],
    classifier_status: 'known', classifier_label: 'Stop', classifier_score: .92, detector_score: .81,
    track_id: null, model_id: 'sign' }
  it('labels known sign/light and rejected/unknown without inventing a fine label', () => {
    expect(overlayLabel(box)).toContain('Dừng (STOP) · D 81% · C 92%')
    expect(fineLabel({ ...box, coarse_class: 'traffic_light', classifier_label: 'red' })).toBe('Đỏ')
    expect(overlayLabel({ ...box, classifier_status: 'rejected' })).toContain('Từ chối · D 81%')
    expect(fineLabel({ ...box, classifier_status: 'unknown' })).toBe('Chưa xác định')
    expect(fineLabel({ ...box, classifier_label: 'No entry' })).toBe('Cấm đi vào')
  })
  it('truncates by measured available width at bounds', () => {
    const measure = (text: string) => Array.from(text).reduce((width, c) => width + (c === 'M' ? 10 : 3), 0)
    expect(fitLabel('MMMMabc', measure, 24)).toBe('MM…')
    expect(fitLabel('M', measure, 0)).toBe('')
  })
})
