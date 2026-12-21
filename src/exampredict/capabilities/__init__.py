"""Discipline-level capability packs (registry, contracts and gap mapping only).

In P1 every capability is ``planned``: nothing here generates or validates tasks. A course's
taxonomy maps its task types to capability ids; task types without a capability are reported as
gaps instead of being forced into an unrelated pack.
"""
from exampredict.capabilities.registry import SPECS, CapabilitySpec, all_ids, get, map_task_types

__all__ = ["SPECS", "CapabilitySpec", "all_ids", "get", "map_task_types"]
