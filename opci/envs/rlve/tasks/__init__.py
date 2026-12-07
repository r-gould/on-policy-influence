"""RLVE-derived algorithmic tasks for mixed-environment training."""

from opci.envs.rlve.tasks.multiplication import TASK as multiplication
from opci.envs.rlve.tasks.addition import TASK as addition
from opci.envs.rlve.tasks.subtraction import TASK as subtraction
from opci.envs.rlve.tasks.sorting import TASK as sorting
from opci.envs.rlve.tasks.find_max import TASK as find_max
from opci.envs.rlve.tasks.find_min import TASK as find_min
from opci.envs.rlve.tasks.shortest_path import TASK as shortest_path
from opci.envs.rlve.tasks.minimum_spanning_tree import TASK as minimum_spanning_tree
from opci.envs.rlve.tasks.reverse_string import TASK as reverse_string
from opci.envs.rlve.tasks.count_char import TASK as count_char

ALL_TASKS = {
    "multiplication": multiplication,
    "addition": addition,
    "subtraction": subtraction,
    "sorting": sorting,
    "find_max": find_max,
    "find_min": find_min,
    "shortest_path": shortest_path,
    "minimum_spanning_tree": minimum_spanning_tree,
    "reverse_string": reverse_string,
    "count_char": count_char,
}

CLUSTERS = {
    "arithmetic": ["multiplication", "addition", "subtraction"],
    "list": ["sorting", "find_max", "find_min"],
    "graph": ["shortest_path", "minimum_spanning_tree"],
    "string": ["reverse_string", "count_char"],
}
