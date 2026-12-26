# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Project root_agent/app entrypoint delegating to expense_agent."""

from google.adk.apps import App, ResumabilityConfig

from expense_agent.agent import build_expense_workflow

# Keep root_agent.name in sync with create_params.root_agent_name in
# agents-cli-manifest.yaml so telemetry and agents-cli commands stay aligned.
root_agent = build_expense_workflow(name="ambient_expense_agent")

app = App(
    root_agent=root_agent,
    name="app",
    resumability_config=ResumabilityConfig(is_resumable=True),
)
