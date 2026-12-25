import { type Table } from "../physics/table";
import { type CueAction } from "../physics/cue";
import { type GameState } from "../game/state";
import { takeShot } from "../game/game";
import { type Candidate } from "./candidates";

// Aim correction. candidates.ts aims with pure geometry: the ghost ball for
// cuts, mirror images for banks and kicks. The engine is more physical than
// that: a sliding cue ball throws the object ball off the ghost-ball line
// (1.5° at a 10° cut, about 3.4° from 30° up), and a cushion doesn't return
// the ball at the mirror angle. Over a table length either error is wider than
// a pocket, so most geometric bank and cut candidates missed.
//
// refineAim fixes the aim the way a player does: shoot it, see which side of
// the pocket the target went, adjust. Each try is one engine simulation; the
// adjustment is a secant step on the signed miss distance. Only the angle
// changes. Power and spin stay as the candidate set them, and the correction
// is clamped so a candidate can't turn into a different shot.

/** Largest correction refineAim will make, in radians (about 7°). */
export const MAX_AIM_CORRECTION = 0.12;
/** First probe offset for the secant search, in radians. */
const PROBE = 0.01;
/** Secant steps after the two initial probes. */
const STEPS = 4;

/**
 * How far the target ball passes from the intended pocket on its planned
 * path, signed by which side of its direction of travel the pocket lies on.
 * 0 means it dropped in that pocket; null means there's no usable signal (the
 * cue ball touched nothing, or the target dropped in a different pocket).
 *
 * Only the planned path counts: the reading stops once the target has taken
 * more cushions than the shot planned for it (a bank's rails, none for the
 * rest). After a miss the ball keeps travelling, and a later leg passing near
 * the pocket would otherwise make the signal jump around.
 */
export const signedMiss = (
  g: GameState,
  table: Table,
  action: CueAction,
  cand: Candidate,
): number | null => {
  const { sim } = takeShot(g, table, action, { recordFrames: true });
  if (sim.firstContact === null || !sim.frames) return null;
  const pocket = table.pockets.find((p) => p.id === cand.pocketId);
  if (!pocket) return null;

  // When the planned path ends: the target's first cushion past the plan.
  const plannedRails = cand.kind === "bank" ? cand.railsPlanned : 0;
  let rails = 0;
  let cutoff = Infinity;
  for (const e of sim.events) {
    if (!e.balls.includes(cand.targetBall)) continue;
    if (e.kind === "pocket") {
      return e.pocket === cand.pocketId ? 0 : null;
    }
    if (e.kind === "ball-cushion" && ++rails > plannedRails) {
      cutoff = e.time;
      break;
    }
  }

  const P = pocket.center;
  let best = Infinity;
  let sign = 1;
  let prev: { x: number; y: number } | null = null;
  for (const f of sim.frames) {
    if (f.t > cutoff + 1e-9) break;
    const b = f.balls.find((x) => x.id === cand.targetBall);
    if (!b) continue;
    if (prev && (b.x !== prev.x || b.y !== prev.y)) {
      // Closest point to the pocket on the segment since the last frame.
      const vx = b.x - prev.x;
      const vy = b.y - prev.y;
      const t = Math.max(0, Math.min(1, ((P.x - prev.x) * vx + (P.y - prev.y) * vy) / (vx * vx + vy * vy)));
      const cx = prev.x + vx * t;
      const cy = prev.y + vy * t;
      const d = Math.hypot(P.x - cx, P.y - cy);
      if (d < best) {
        best = d;
        sign = Math.sign(vx * (P.y - cy) - vy * (P.x - cx)) || 1;
      }
    }
    prev = { x: b.x, y: b.y };
  }
  return best === Infinity ? null : sign * best;
};

/**
 * The candidate's action with its aim angle corrected by simulation. Returns
 * the original action when the engine gives no usable signal.
 */
export const refineAim = (
  g: GameState,
  table: Table,
  cand: Candidate,
): CueAction => {
  const base = cand.action;
  const clamp = (phi: number): number =>
    Math.max(base.phi - MAX_AIM_CORRECTION, Math.min(base.phi + MAX_AIM_CORRECTION, phi));

  let a = base;
  let ma = signedMiss(g, table, a, cand);
  if (ma === null || ma === 0) return base;
  // The best try so far, by distance from the pocket. Secant steps can
  // overshoot a good aim on a bumpy signal, so the last try isn't kept blindly.
  let best = { action: base, miss: Math.abs(ma) };
  let b: CueAction = { ...base, phi: base.phi + PROBE };
  let mb = signedMiss(g, table, b, cand);
  for (let i = 0; mb !== null; i++) {
    if (Math.abs(mb) < best.miss) best = { action: b, miss: Math.abs(mb) };
    if (mb === 0 || i === STEPS) break;
    const slope = (mb - ma) / (b.phi - a.phi);
    if (Math.abs(slope) < 1e-6) break;
    const next = clamp(b.phi - mb / slope);
    if (next === b.phi) break;
    a = b;
    ma = mb;
    b = { ...base, phi: next };
    mb = signedMiss(g, table, b, cand);
  }
  return best.action;
};
