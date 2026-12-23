# Copyright 2026 Inria (cyrille kenfack & davide frey). All Rights Reserved.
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
"""Flower decentralized federated learning runtime.

`NodeApp` defines the training, evaluation, and peer-to-peer exchange logic of an app,
and `DNode` runs apps on a network node. Both build on `nodemanager`, an optional
dependency installed with `pip install "flwr[decentralized]"`. Apps can be deployed on
real nodes or run in a discrete-event simulation with `flower-super-dnode`.
"""
