# Copyright 2026 Flower Labs GmbH. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""XGBoost model aggregation shared by Flower's bagging strategies."""

import json


def aggregate_bagging(bst_prev_org: bytes, bst_curr_org: bytes) -> bytes:
    """Append the trees and boosting rounds from a client's JSON model."""
    if not bst_curr_org:
        return bst_prev_org
    if not bst_prev_org:
        return bst_curr_org

    previous = json.loads(bst_prev_org)
    current = json.loads(bst_curr_org)
    previous_model = previous["learner"]["gradient_booster"]["model"]
    current_model = current["learner"]["gradient_booster"]["model"]
    previous_count = len(previous_model["trees"])

    # Preserve the output group of each tree, including every class in a round.
    for index, (tree, group) in enumerate(
        zip(current_model["trees"], current_model["tree_info"], strict=True)
    ):
        tree["id"] = previous_count + index
        previous_model["trees"].append(tree)
        previous_model["tree_info"].append(group)

    # The client may send several local boosting rounds in a single update.
    previous_model["iteration_indptr"].extend(
        previous_count + boundary for boundary in current_model["iteration_indptr"][1:]
    )
    previous_model["gbtree_model_param"]["num_trees"] = str(
        len(previous_model["trees"])
    )
    return json.dumps(previous).encode()
