# State Entity Relationship Diagram

## Schema

<!-- BEGIN_SQLALCHEMY_DOCS -->
```mermaid

---
    config:
        layout: elk
---
erDiagram
  agent {
    CHAR(32) agent_id PK,FK
    BIGINT config_version FK
    VARCHAR default_space_id FK
    VARCHAR app_spec
    TIMESTAMP created_at
    TIMESTAMP deleted_at "nullable"
    VARCHAR flwr_aid
    TIMESTAMP updated_at
  }

  agent_config {
    CHAR(32) agent_id PK,FK
    BIGINT version PK
    VARCHAR avatar
    VARCHAR color
    TIMESTAMP created_at
    TEXT description "nullable"
    VARCHAR name
    VARCHAR title "nullable"
  }

  automation {
    INTEGER automation_id PK
    CHAR(32) agent_id FK "nullable"
    TIMESTAMP created_at
    VARCHAR federation_id "nullable"
    BIGINT fixed_interval "nullable"
    VARCHAR flwr_aid
    TIMESTAMP next_run_at
    INTEGER remaining_runs "nullable"
    BIGINT series_id "nullable"
    BLOB start_run_request "nullable"
    VARCHAR status
    TIMESTAMP stopped_at "nullable"
    VARCHAR title
    TIMESTAMP updated_at
  }

  compacted_contexts {
    BIGINT id PK
    CHAR(32) agent_id FK
    TIMESTAMP created_at
    TEXT text
    BIGINT through_event_id
    BIGINT token_count
  }

  connector {
    INTEGER connector_id PK
    CHAR(32) agent_id FK "nullable"
    VARCHAR config_json
    VARCHAR connector_ref
    TIMESTAMP created_at
    VARCHAR created_by
    VARCHAR credentials_json
    TIMESTAMP deleted_at "nullable"
    VARCHAR deleted_by "nullable"
    VARCHAR federation_id "nullable"
  }

  connector_oauth_session {
    VARCHAR oauth_session_id PK
    CHAR(32) agent_id FK "nullable"
    TIMESTAMP completed_at "nullable"
    VARCHAR connector_ref
    TIMESTAMP created_at
    TIMESTAMP expires_at
    VARCHAR federation_id "nullable"
    VARCHAR flwr_aid
    VARCHAR pkce_verifier "nullable"
    VARCHAR redirect_uri
    VARCHAR state
  }

  connector_tool_permission {
    INTEGER connector_id PK,FK
    VARCHAR tool_name PK
    VARCHAR permission
  }

  events {
    CHAR(32) event_id PK
    VARCHAR space_id FK "nullable"
    TIMESTAMP created_at
    JSON payload
    TEXT type
  }

  fab {
    VARCHAR fab_hash PK
    BLOB content
    VARCHAR verifications
  }

  federation_app {
    VARCHAR app_id PK
    VARCHAR federation_id PK
    TIMESTAMP added_at
    VARCHAR added_by
    VARCHAR app_type
    VARCHAR color "nullable"
    VARCHAR description "nullable"
    VARCHAR display_name "nullable"
    VARCHAR fab_hash
    BOOLEAN is_hub_app "nullable"
    TIMESTAMP updated_at
  }

  file {
    VARCHAR key PK
    VARCHAR scope PK
    BOOLEAN is_deleted
    BIGINT latest_revision
    BIGINT size_bytes
  }

  file_revision {
    VARCHAR key PK
    BIGINT revision PK
    VARCHAR scope PK
    TIMESTAMP created_at
    BLOB data
  }

  message {
    VARCHAR message_id PK
    VARCHAR reply_to_message_id FK "nullable"
    TIMESTAMP acknowledged_at "nullable"
    TIMESTAMP cancelled_at "nullable"
    BOOLEAN cleared
    DOUBLE created_at
    BIGINT dst_node_id
    BIGINT dst_task_id "nullable"
    TIMESTAMP expires_at
    VARCHAR group_id
    VARCHAR message_type
    BIGINT run_id
    BIGINT src_node_id
    BIGINT src_task_id "nullable"
    DOUBLE ttl
  }

  node {
    FLOAT heartbeat_interval "nullable"
    VARCHAR last_activated_at "nullable"
    VARCHAR last_deactivated_at "nullable"
    VARCHAR location "nullable"
    VARCHAR name "nullable"
    BIGINT node_id UK "nullable"
    FLOAT online_until "nullable"
    VARCHAR owner_aid "nullable"
    VARCHAR owner_name "nullable"
    BLOB public_key UK "nullable"
    VARCHAR registered_at "nullable"
    VARCHAR status "nullable"
    VARCHAR unregistered_at "nullable"
  }

  nonce_store {
    VARCHAR namespace PK
    VARCHAR nonce PK
    FLOAT expires_at
  }

  object_children {
    VARCHAR child_id PK,FK
    VARCHAR parent_id PK,FK
  }

  object_push_session_pending {
    VARCHAR object_id PK
    VARCHAR session_id PK,FK
  }

  object_push_session_roots {
    VARCHAR root_object_id PK
    VARCHAR session_id FK
  }

  object_push_sessions {
    VARCHAR session_id PK
    TIMESTAMP expires_at
    INTEGER pending_count
    BIGINT run_id
  }

  objects {
    VARCHAR object_id PK "nullable"
    BLOB content "nullable"
    INTEGER is_available
    INTEGER ref_count
  }

  objectstore_locks {
    VARCHAR lock_id PK
    INTEGER lock_value
  }

  run {
    CHAR(32) agent_id FK "nullable"
    VARCHAR space_id FK "nullable"
    BIGINT trigger_item_id FK "nullable"
    BIGINT bytes_recv "nullable"
    BIGINT bytes_sent "nullable"
    FLOAT clientapp_runtime "nullable"
    VARCHAR fab_hash "nullable"
    VARCHAR fab_id "nullable"
    VARCHAR fab_version "nullable"
    VARCHAR federation_config "nullable"
    VARCHAR federation_id "nullable"
    VARCHAR flwr_aid "nullable"
    VARCHAR override_config "nullable"
    BIGINT primary_task_id
    BIGINT run_id UK "nullable"
    BIGINT series_id "nullable"
    VARCHAR usage_reported_at
  }

  run_connector {
    INTEGER connector_id PK
    BIGINT run_id PK
  }

  run_objects {
    VARCHAR object_id PK,FK
    BIGINT run_id PK
  }

  run_series {
    BIGINT series_id PK
    TIMESTAMP created_at
    VARCHAR description "nullable"
    VARCHAR federation_id
    BOOLEAN is_agent
    TIMESTAMP updated_at
  }

  series_context {
    BIGINT series_id PK
    BLOB context "nullable"
  }

  series_runs {
    INTEGER id PK
    BIGINT run_id UK
    BIGINT series_id
  }

  space {
    VARCHAR id PK
    TIMESTAMP archived_at "nullable"
    BOOLEAN can_add_supernodes
    BOOLEAN can_archive
    BOOLEAN can_invite_members
    TIMESTAMP created_at
    VARCHAR description "nullable"
    BOOLEAN simulation
    VARCHAR title
  }

  space_item {
    BIGINT id PK
    CHAR(32) agent_id FK "nullable"
    VARCHAR space_id FK
    TEXT content
    TIMESTAMP created_at
    VARCHAR flwr_aid "nullable"
    VARCHAR type
  }

  space_participant {
    CHAR(32) agent_id FK "nullable"
    VARCHAR space_id FK
    VARCHAR flwr_aid "nullable"
    BIGINT read_through_item_id
  }

  task {
    TIMESTAMP active_until "nullable"
    INTEGER connector_id "nullable"
    VARCHAR connector_ref "nullable"
    VARCHAR details
    VARCHAR fab_hash "nullable"
    TIMESTAMP finished_at "nullable"
    VARCHAR model_ref "nullable"
    TIMESTAMP pending_at
    BIGINT run_id
    TIMESTAMP running_at "nullable"
    VARCHAR space_id "nullable"
    TIMESTAMP starting_at "nullable"
    VARCHAR sub_status
    BIGINT task_id UK
    VARCHAR token "nullable"
    VARCHAR type
  }

  task_event {
    BIGINT id PK
    BIGINT task_id FK
    VARCHAR data
    VARCHAR event
    BIGINT run_id
    TIMESTAMP timestamp
  }

  task_logs {
    BIGINT task_id FK
    VARCHAR log
    FLOAT timestamp
  }

  task_message {
    VARCHAR message_id PK
    BIGINT dst_task_id FK
    BIGINT src_task_id FK
    BLOB content "nullable"
    FLOAT created_at
    BLOB error "nullable"
    VARCHAR message_type
    VARCHAR reply_to_message_id "nullable"
    BIGINT run_id
    FLOAT ttl
  }

  task_usage {
    INTEGER id PK
    BIGINT task_id FK
    TIMESTAMP created_at
    BIGINT input_tokens "nullable"
    BIGINT output_tokens "nullable"
    VARCHAR provider
    TIMESTAMP reported_at "nullable"
    BIGINT run_id
    BIGINT total_tokens "nullable"
    VARCHAR usage_type
  }

  user_event_feeds {
    VARCHAR user_id PK
    BIGINT last_seq
  }

  user_events {
    BIGINT seq PK
    VARCHAR user_id PK,FK
    CHAR(32) event_id FK
  }

  agent_config ||--o| agent : agent_id
  agent_config ||--o{ agent : config_version
  space ||--o{ agent : default_space_id
  agent ||--o| agent_config : agent_id
  agent ||--o{ automation : agent_id
  agent ||--o{ compacted_contexts : agent_id
  agent ||--o{ connector : agent_id
  agent ||--o{ connector_oauth_session : agent_id
  connector ||--o| connector_tool_permission : connector_id
  space ||--o{ events : space_id
  message ||--o{ message : reply_to_message_id
  objects ||--o| object_children : parent_id
  objects ||--o| object_children : child_id
  object_push_sessions ||--o| object_push_session_pending : session_id
  object_push_sessions ||--o{ object_push_session_roots : session_id
  space ||--o{ run : space_id
  agent ||--o{ run : agent_id
  space_item ||--o{ run : trigger_item_id
  objects ||--o| run_objects : object_id
  space ||--o{ space_item : space_id
  agent ||--o{ space_item : agent_id
  space ||--o{ space_participant : space_id
  agent ||--o{ space_participant : agent_id
  task ||--o{ task_event : task_id
  task ||--o{ task_logs : task_id
  task ||--o{ task_message : src_task_id
  task ||--o{ task_message : dst_task_id
  task ||--o{ task_usage : task_id
  user_event_feeds ||--o| user_events : user_id
  events ||--o{ user_events : event_id

```
<!-- END_SQLALCHEMY_DOCS -->

The `user_events` primary key is `(user_id, seq)`, and the
`connector_tool_permission` primary key is `(connector_id, tool_name)`. Each
parent can have many rows in these tables. Paracelsus renders the relationships
as zero-or-one because it treats each column in a composite primary key as
individually unique.
