"""Walking utilities for MaaSSim.

This module encapsulates the logic to generate feasible pickup and dropoff
locations (PUDO points), compute walking effort and expose KPIs for logging.
"""
from dataclasses import dataclass, asdict
from typing import Optional

import pandas as pd
from dotmap import DotMap


@dataclass
class WalkingPlan:
    pickup_node: int
    dropoff_node: int
    walk_distance: float
    walk_time: float
    drop_walk_distance: float
    drop_walk_time: float
    meet_time: float
    veh_time: float

    def to_dict(self):
        return asdict(self)


class WalkingManager:
    def __init__(self, sim):
        self.sim = sim
        params = getattr(sim.params, "walking", DotMap()) or DotMap()
        self.max_distance = params.get("max_distance", 200)

    def candidate_pudos(self, anchor: int) -> pd.Series:
        dist = self._get_distances(anchor)
        return dist[dist <= self.max_distance].sort_values()

    def walking_time(self, origin: int, target: int) -> Optional[float]:
        return self._time_value(self.sim.skims.walk, origin, target)

    def walking_distance(self, origin: int, target: int) -> Optional[float]:
        return self._distance_value(self.sim.skims.dist, origin, target)

    def build_plan(self, passenger, vehicle, request) -> Optional[WalkingPlan]:
        pickup = self._choose_pickup(passenger, vehicle, request.origin)
        dropoff = self._choose_dropoff(request.destination)
        if pickup is None or dropoff is None:
            return None
        drop_node, drop_walk_dist, drop_walk_time = dropoff
        pickup_node, walk_dist, walk_time, veh_time = pickup
        meet_time = max(walk_time, veh_time)
        return WalkingPlan(
            pickup_node=pickup_node,
            dropoff_node=drop_node,
            walk_distance=walk_dist,
            walk_time=walk_time,
            drop_walk_distance=drop_walk_dist,
            drop_walk_time=drop_walk_time,
            meet_time=meet_time,
            veh_time=veh_time,
        )

    def apply_plan(self, passenger, plan: DotMap):
        if not plan:
            return
        passenger.pickup_node = plan.pickup_node
        passenger.dropoff_node = plan.dropoff_node
        passenger.walking_plan = plan
        schedule = passenger.schedule.copy()
        if "od" in schedule.columns:
            mask_pickup = schedule.od == "o"
            mask_drop = schedule.od == "d"
            schedule.loc[mask_pickup, "node"] = plan.pickup_node
            schedule.loc[mask_drop, "node"] = plan.dropoff_node
        passenger.schedule = schedule

    def kpis(self) -> pd.DataFrame:
        records = []
        for pax in self.sim.pax.values():
            plan = getattr(pax, "walking_plan", None)
            if not plan:
                continue
            records.append(
                {
                    "pax": pax.id,
                    "pickup_walk_m": plan.walk_distance,
                    "pickup_walk_s": plan.walk_time,
                    "drop_walk_m": plan.drop_walk_distance,
                    "drop_walk_s": plan.drop_walk_time,
                }
            )
        return pd.DataFrame(records)

    def log_kpis(self, logger):
        df = self.kpis()
        if df.empty:
            logger.info("Walking KPIs: no passengers assigned walking plans")
            return
        logger.info(
            "Walking KPIs: avg pickup walk %.1fm (%.1fs), avg drop walk %.1fm (%.1fs)",
            df.pickup_walk_m.mean(),
            df.pickup_walk_s.mean(),
            df.drop_walk_m.mean(),
            df.drop_walk_s.mean(),
        )

    def _choose_dropoff(self, destination: int):
        candidates = self.candidate_pudos(destination)
        if candidates.empty:
            distance = self.walking_distance(destination, destination)
            time = self.walking_time(destination, destination)
            if distance is None or distance > self.max_distance:
                return None
            return destination, distance, time
        node = candidates.index[0]
        dist = candidates.iloc[0]
        time = self.walking_time(node, destination)
        return node, dist, time

    def _choose_pickup(self, passenger, vehicle, origin: int):
        candidates = self.candidate_pudos(origin)
        if candidates.empty:
            return None
        best = None
        for node, walk_dist in candidates.items():
            dist = self.walking_distance(passenger.pax.pos, node)
            if dist is None or dist > self.max_distance:
                continue
            walk_time = self.walking_time(passenger.pax.pos, node)
            veh_time = self._time_value(self.sim.skims.ride, vehicle.veh.pos, node)
            if walk_time is None or veh_time is None:
                continue
            meet_time = max(walk_time, veh_time)
            if best is None or meet_time < best[-1]:
                best = (node, dist, walk_time, veh_time, meet_time)
        if best is None:
            return None
        return best[0], best[1], best[2], best[3]

    def _get_distances(self, node: int) -> pd.Series:
        dist = pd.Series(dtype=float)
        try:
            dist = self.sim.skims.dist.loc[node]
        except Exception:
            try:
                dist = self.sim.skims.dist[node]
            except Exception:
                return pd.Series(dtype=float)
        if hasattr(dist, "dropna"):
            return dist.dropna()
        return pd.Series(dist)

    def _time_value(self, df, origin: int, target: int) -> Optional[float]:
        value = self._distance_value(df, origin, target)
        return None if value is None else float(value)

    def _distance_value(self, df, origin: int, target: int) -> Optional[float]:
        for a, b in ((origin, target), (target, origin)):
            try:
                return float(df.loc[a, b])
            except Exception:
                try:
                    return float(df[b][a])
                except Exception:
                    continue
        return None

