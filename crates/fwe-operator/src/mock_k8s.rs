//! In-memory mock Kubernetes API server backing `kube::Client` in controller unit tests.

use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::sync::{Arc, Mutex};

use http::{Method, Request, Response, StatusCode};
use k8s_openapi::api::batch::v1::{Job, JobCondition, JobStatus};
use k8s_openapi::api::core::v1::{Pod, PodStatus};
use k8s_openapi::apimachinery::pkg::apis::meta::v1::{ObjectMeta, OwnerReference};
use kube::client::Body;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

/// A mutating HTTP request observed by [`MockApiserver`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RecordedWrite {
    pub(crate) method: String,
    pub(crate) path: String,
    pub(crate) is_status: bool,
}

#[derive(Default)]
struct ServerState {
    next_id: u64,
    collections: BTreeMap<String, BTreeMap<String, Value>>,
    pod_logs: BTreeMap<(String, String), String>,
    pod_log_errors: BTreeMap<(String, String), (StatusCode, String)>,
    retain_deletes: BTreeSet<(String, String)>,
    writes: Vec<RecordedWrite>,
}

/// Shared handle to an in-memory mock Kubernetes API server.
#[derive(Clone, Default)]
pub(crate) struct MockApiserver {
    state: Arc<Mutex<ServerState>>,
}

impl MockApiserver {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Builds a `kube::Client` routed entirely through this in-memory service.
    pub(crate) fn client(&self) -> kube::Client {
        let this = self.clone();
        let svc = tower::service_fn(move |req: Request<Body>| {
            let server = this.clone();
            async move { Ok::<Response<Body>, Infallible>(server.handle(req).await) }
        });
        kube::Client::new(svc, "default")
    }

    /// Returns a snapshot of all recorded mutating HTTP requests (`POST`, `PUT`, `PATCH`, `DELETE`).
    pub(crate) fn writes(&self) -> Vec<RecordedWrite> {
        self.lock().writes.clone()
    }

    /// Clears the recorded write log between test steps.
    pub(crate) fn clear_writes(&self) {
        self.lock().writes.clear();
    }

    /// Simulates foreground deletion on the next `DELETE` of `(collection_path, name)`:
    /// stamps `metadata.deletionTimestamp` and keeps the object stored until a later `DELETE`.
    pub(crate) fn retain_next_delete(&self, collection_path: &str, name: &str) {
        self.lock()
            .retain_deletes
            .insert((collection_path.to_string(), name.to_string()));
    }

    /// Configures `GET /api/v1/namespaces/{namespace}/pods/{pod_name}/log` to return an HTTP error status.
    pub(crate) fn set_pod_log_error(
        &self,
        namespace: &str,
        pod_name: &str,
        code: StatusCode,
        message: &str,
    ) {
        self.lock().pod_log_errors.insert(
            (namespace.to_string(), pod_name.to_string()),
            (code, message.to_string()),
        );
    }

    /// Inserts or replaces an object directly in storage without recording a client write.
    pub(crate) fn seed<T>(&self, collection_path: &str, obj: &T) -> Result<(), serde_json::Error>
    where
        T: Serialize,
    {
        let mut val = serde_json::to_value(obj)?;
        let mut guard = self.lock();
        guard.next_id += 1;
        let id = guard.next_id;
        ensure_object_metadata(&mut val, id);
        let name = extract_name(&val).unwrap_or_default();
        guard
            .collections
            .entry(collection_path.to_string())
            .or_default()
            .insert(name, val);
        Ok(())
    }

    /// Reads and deserializes a stored object directly from `collection_path`.
    pub(crate) fn get_stored<T>(&self, collection_path: &str, name: &str) -> Option<T>
    where
        T: DeserializeOwned,
    {
        let guard = self.lock();
        let val = guard.collections.get(collection_path)?.get(name)?.clone();
        serde_json::from_value(val).ok()
    }

    /// Marks an existing `Job` as `Complete` (`succeeded = 1`) and registers a completed pod log.
    pub(crate) fn complete_job_with_log(
        &self,
        namespace: &str,
        job_name: &str,
        stdout: &str,
    ) -> Result<(), serde_json::Error> {
        let jobs_col = format!("/apis/batch/v1/namespaces/{namespace}/jobs");
        let pods_col = format!("/api/v1/namespaces/{namespace}/pods");
        let mut job: Job = {
            let guard = self.lock();
            let existing = guard
                .collections
                .get(&jobs_col)
                .and_then(|m| m.get(job_name))
                .cloned()
                .unwrap_or_else(|| {
                    json!({
                        "apiVersion": "batch/v1",
                        "kind": "Job",
                        "metadata": { "name": job_name, "namespace": namespace }
                    })
                });
            serde_json::from_value(existing)?
        };
        job.status = Some(JobStatus {
            active: Some(0),
            succeeded: Some(1),
            failed: Some(0),
            conditions: Some(vec![JobCondition {
                type_: "Complete".to_string(),
                status: "True".to_string(),
                reason: Some("JobComplete".to_string()),
                ..Default::default()
            }]),
            ..Default::default()
        });
        self.seed(&jobs_col, &job)?;
        let stored_job: Job = self.get_stored(&jobs_col, job_name).unwrap_or(job);
        let job_uid = stored_job.metadata.uid.clone().unwrap_or_default();
        let pod_name = if job_uid.is_empty() {
            format!("{job_name}-pod-0")
        } else {
            format!("{job_name}-{job_uid}-pod-0")
        };

        let mut labels = BTreeMap::new();
        labels.insert(
            "batch.kubernetes.io/job-name".to_string(),
            job_name.to_string(),
        );
        labels.insert("job-name".to_string(), job_name.to_string());
        let owner_references = if job_uid.is_empty() {
            None
        } else {
            labels.insert(
                "batch.kubernetes.io/controller-uid".to_string(),
                job_uid.clone(),
            );
            labels.insert("controller-uid".to_string(), job_uid.clone());
            Some(vec![OwnerReference {
                api_version: "batch/v1".to_string(),
                kind: "Job".to_string(),
                name: job_name.to_string(),
                uid: job_uid,
                controller: Some(true),
                block_owner_deletion: Some(true),
            }])
        };
        let pod = Pod {
            metadata: ObjectMeta {
                name: Some(pod_name.clone()),
                namespace: Some(namespace.to_string()),
                labels: Some(labels),
                owner_references,
                ..Default::default()
            },
            status: Some(PodStatus {
                phase: Some("Succeeded".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        self.seed(&pods_col, &pod)?;
        self.lock()
            .pod_logs
            .insert((namespace.to_string(), pod_name), stdout.to_string());
        Ok(())
    }

    /// Marks an existing `Job` as `Failed` (`failed = 1`) with `message` and optional pod log.
    pub(crate) fn fail_job(
        &self,
        namespace: &str,
        job_name: &str,
        message: &str,
        pod_stdout: Option<&str>,
    ) -> Result<(), serde_json::Error> {
        let jobs_col = format!("/apis/batch/v1/namespaces/{namespace}/jobs");
        let mut job: Job = {
            let guard = self.lock();
            let existing = guard
                .collections
                .get(&jobs_col)
                .and_then(|m| m.get(job_name))
                .cloned()
                .unwrap_or_else(|| {
                    json!({
                        "apiVersion": "batch/v1",
                        "kind": "Job",
                        "metadata": { "name": job_name, "namespace": namespace }
                    })
                });
            serde_json::from_value(existing)?
        };
        job.status = Some(JobStatus {
            active: Some(0),
            succeeded: Some(0),
            failed: Some(1),
            conditions: Some(vec![JobCondition {
                type_: "Failed".to_string(),
                status: "True".to_string(),
                reason: Some("BackoffLimitExceeded".to_string()),
                message: Some(message.to_string()),
                ..Default::default()
            }]),
            ..Default::default()
        });
        self.seed(&jobs_col, &job)?;

        if let Some(stdout) = pod_stdout {
            let stored_job: Job = self.get_stored(&jobs_col, job_name).unwrap_or(job);
            let job_uid = stored_job.metadata.uid.clone().unwrap_or_default();
            let pods_col = format!("/api/v1/namespaces/{namespace}/pods");
            let pod_name = if job_uid.is_empty() {
                format!("{job_name}-pod-0")
            } else {
                format!("{job_name}-{job_uid}-pod-0")
            };
            let mut labels = BTreeMap::new();
            labels.insert(
                "batch.kubernetes.io/job-name".to_string(),
                job_name.to_string(),
            );
            labels.insert("job-name".to_string(), job_name.to_string());
            let owner_references = if job_uid.is_empty() {
                None
            } else {
                labels.insert(
                    "batch.kubernetes.io/controller-uid".to_string(),
                    job_uid.clone(),
                );
                labels.insert("controller-uid".to_string(), job_uid.clone());
                Some(vec![OwnerReference {
                    api_version: "batch/v1".to_string(),
                    kind: "Job".to_string(),
                    name: job_name.to_string(),
                    uid: job_uid,
                    controller: Some(true),
                    block_owner_deletion: Some(true),
                }])
            };
            let pod = Pod {
                metadata: ObjectMeta {
                    name: Some(pod_name.clone()),
                    namespace: Some(namespace.to_string()),
                    labels: Some(labels),
                    owner_references,
                    ..Default::default()
                },
                status: Some(PodStatus {
                    phase: Some("Failed".to_string()),
                    ..Default::default()
                }),
                ..Default::default()
            };
            self.seed(&pods_col, &pod)?;
            self.lock()
                .pod_logs
                .insert((namespace.to_string(), pod_name), stdout.to_string());
        }
        Ok(())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ServerState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) async fn handle(&self, req: Request<Body>) -> Response<Body> {
        let method = req.method().clone();
        let path = req.uri().path().to_string();
        let query = req.uri().query().unwrap_or("").to_string();
        let content_type = req
            .headers()
            .get(http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();

        let body_bytes = match req.into_body().collect_bytes().await {
            Ok(b) => b.to_vec(),
            Err(err) => {
                return status_response(
                    StatusCode::BAD_REQUEST,
                    "BadRequest",
                    &format!("failed to read request body: {err}"),
                );
            }
        };

        if method == Method::GET
            && let Some((ns, pod_name)) = parse_pod_log_path(&path)
        {
            if let Some((err_code, err_msg)) = self
                .lock()
                .pod_log_errors
                .get(&(ns.clone(), pod_name.clone()))
                .cloned()
            {
                return status_response(err_code, "LogError", &err_msg);
            }
            let maybe_log = self.lock().pod_logs.get(&(ns, pod_name)).cloned();
            return match maybe_log {
                Some(text) => text_response(StatusCode::OK, &apply_pod_log_params(&text, &query)),
                None => status_response(StatusCode::NOT_FOUND, "NotFound", "pod log not found"),
            };
        }

        let (base_path, is_status) = match path.strip_suffix("/status") {
            Some(prefix) => (prefix, true),
            None => (path.as_str(), false),
        };

        if matches!(
            method,
            Method::POST | Method::PUT | Method::PATCH | Method::DELETE
        ) {
            self.lock().writes.push(RecordedWrite {
                method: method.to_string(),
                path: path.clone(),
                is_status,
            });
        }

        match method {
            Method::GET => self.handle_get(base_path, &query),
            Method::POST => self.handle_post(base_path, &body_bytes),
            Method::PUT => self.handle_put(base_path, is_status, &body_bytes),
            Method::PATCH => self.handle_patch(base_path, is_status, &content_type, &body_bytes),
            Method::DELETE => self.handle_delete(base_path),
            _ => status_response(
                StatusCode::METHOD_NOT_ALLOWED,
                "MethodNotAllowed",
                "unsupported HTTP method",
            ),
        }
    }

    fn handle_get(&self, base_path: &str, query: &str) -> Response<Body> {
        let guard = self.lock();
        if is_collection_path(base_path) {
            let selector = parse_label_selector(query);
            let mut items: Vec<Value> = Vec::new();
            for (stored_col, map) in &guard.collections {
                if collection_matches_list_path(stored_col, base_path) {
                    items.extend(
                        map.values()
                            .filter(|obj| matches_label_selector(obj, &selector))
                            .cloned(),
                    );
                }
            }
            let list = json!({
                "apiVersion": list_api_version(base_path),
                "kind": "List",
                "metadata": { "resourceVersion": "1" },
                "items": items,
            });
            return json_response(StatusCode::OK, &list);
        }

        let Some((col, name)) = split_item_path(base_path) else {
            return status_response(StatusCode::NOT_FOUND, "NotFound", "invalid path");
        };
        match guard.collections.get(col).and_then(|m| m.get(name)) {
            Some(val) => json_response(StatusCode::OK, val),
            None => status_response(
                StatusCode::NOT_FOUND,
                "NotFound",
                &format!("{name} not found"),
            ),
        }
    }

    fn handle_post(&self, base_path: &str, body: &[u8]) -> Response<Body> {
        let Ok(mut incoming) = parse_payload(body, "application/json") else {
            return status_response(StatusCode::BAD_REQUEST, "BadRequest", "invalid JSON body");
        };
        let Some(name) = extract_name(&incoming) else {
            return status_response(
                StatusCode::BAD_REQUEST,
                "BadRequest",
                "missing metadata.name",
            );
        };
        let mut guard = self.lock();
        if guard
            .collections
            .get(base_path)
            .is_some_and(|m| m.contains_key(&name))
        {
            return status_response(
                StatusCode::CONFLICT,
                "AlreadyExists",
                &format!("{name} already exists"),
            );
        }
        guard.next_id += 1;
        let id = guard.next_id;
        ensure_object_metadata(&mut incoming, id);
        if let Some(ns) = namespace_from_collection(base_path)
            && let Some(meta) = incoming.get_mut("metadata").and_then(Value::as_object_mut)
        {
            meta.insert("namespace".to_string(), Value::String(ns.to_string()));
        }
        guard
            .collections
            .entry(base_path.to_string())
            .or_default()
            .insert(name, incoming.clone());
        json_response(StatusCode::CREATED, &incoming)
    }

    fn handle_put(&self, base_path: &str, is_status: bool, body: &[u8]) -> Response<Body> {
        let Some((col, name)) = split_item_path(base_path) else {
            return status_response(StatusCode::NOT_FOUND, "NotFound", "invalid item path");
        };
        let Ok(mut incoming) = parse_payload(body, "application/json") else {
            return status_response(StatusCode::BAD_REQUEST, "BadRequest", "invalid JSON body");
        };
        let mut guard = self.lock();
        guard.next_id += 1;
        let id = guard.next_id;
        let Some(existing) = guard.collections.get_mut(col).and_then(|m| m.get_mut(name)) else {
            return status_response(
                StatusCode::NOT_FOUND,
                "NotFound",
                &format!("{name} not found"),
            );
        };
        if let Some(err_resp) = check_resource_version_conflict(existing, &incoming, name) {
            return err_resp;
        }

        if is_status {
            if let Some(new_status) = incoming.get("status").cloned()
                && let Some(obj) = existing.as_object_mut()
            {
                obj.insert("status".to_string(), new_status);
            }
            bump_resource_version(existing, id);
            let out = existing.clone();
            return json_response(StatusCode::OK, &out);
        }

        let preserved_status = existing.get("status").cloned();
        let preserved_uid = existing.get("metadata").and_then(|m| m.get("uid")).cloned();
        let old_spec = existing.get("spec").cloned();
        let old_gen = existing
            .get("metadata")
            .and_then(|m| m.get("generation"))
            .and_then(Value::as_i64)
            .unwrap_or(1);
        ensure_object_metadata(&mut incoming, id);
        let next_gen = if incoming.get("spec") != old_spec.as_ref() {
            old_gen + 1
        } else {
            old_gen
        };
        if let Some(meta) = incoming.get_mut("metadata").and_then(Value::as_object_mut) {
            if let Some(uid) = preserved_uid {
                meta.insert("uid".to_string(), uid);
            }
            meta.insert("generation".to_string(), json!(next_gen));
        }
        if let Some(obj) = incoming.as_object_mut() {
            if let Some(st) = preserved_status {
                obj.insert("status".to_string(), st);
            } else {
                obj.remove("status");
            }
        }
        *existing = incoming.clone();
        json_response(StatusCode::OK, &incoming)
    }

    fn handle_patch(
        &self,
        base_path: &str,
        is_status: bool,
        content_type: &str,
        body: &[u8],
    ) -> Response<Body> {
        let Some((col, name)) = split_item_path(base_path) else {
            return status_response(StatusCode::NOT_FOUND, "NotFound", "invalid item path");
        };
        let Ok(patch_val) = parse_payload(body, content_type) else {
            return status_response(StatusCode::BAD_REQUEST, "BadRequest", "invalid patch body");
        };
        let is_apply = content_type.contains("apply-patch");

        let mut guard = self.lock();
        guard.next_id += 1;
        let id = guard.next_id;

        if !is_status
            && is_apply
            && !guard
                .collections
                .get(col)
                .is_some_and(|m| m.contains_key(name))
        {
            let mut created = patch_val;
            if let Some(meta) = created.get_mut("metadata").and_then(Value::as_object_mut) {
                meta.insert("name".to_string(), Value::String(name.to_string()));
                if let Some(ns) = namespace_from_collection(col) {
                    meta.insert("namespace".to_string(), Value::String(ns.to_string()));
                }
            }
            if let Some(obj) = created.as_object_mut() {
                obj.remove("status");
            }
            ensure_object_metadata(&mut created, id);
            guard
                .collections
                .entry(col.to_string())
                .or_default()
                .insert(name.to_string(), created.clone());
            return json_response(StatusCode::CREATED, &created);
        }

        let Some(existing) = guard.collections.get_mut(col).and_then(|m| m.get_mut(name)) else {
            return status_response(
                StatusCode::NOT_FOUND,
                "NotFound",
                &format!("{name} not found"),
            );
        };
        if let Some(err_resp) = check_resource_version_conflict(existing, &patch_val, name) {
            return err_resp;
        }

        if is_status {
            if let Some(patch_status) = patch_val.get("status") {
                if is_apply {
                    if let Some(obj) = existing.as_object_mut() {
                        obj.insert("status".to_string(), patch_status.clone());
                    }
                } else {
                    let mut current_status = existing
                        .get("status")
                        .cloned()
                        .unwrap_or_else(|| Value::Object(Map::new()));
                    json_merge_patch(&mut current_status, patch_status);
                    if let Some(obj) = existing.as_object_mut() {
                        obj.insert("status".to_string(), current_status);
                    }
                }
            }
            bump_resource_version(existing, id);
            let out = existing.clone();
            return json_response(StatusCode::OK, &out);
        }

        let preserved_status = existing.get("status").cloned();
        let old_spec = existing.get("spec").cloned();
        let old_gen = existing
            .get("metadata")
            .and_then(|m| m.get("generation"))
            .and_then(Value::as_i64)
            .unwrap_or(1);
        json_merge_patch(existing, &patch_val);
        if let Some(obj) = existing.as_object_mut() {
            if let Some(st) = preserved_status {
                obj.insert("status".to_string(), st);
            } else {
                obj.remove("status");
            }
        }
        let next_gen = if existing.get("spec") != old_spec.as_ref() {
            old_gen + 1
        } else {
            old_gen
        };
        if let Some(meta) = existing.get_mut("metadata").and_then(Value::as_object_mut) {
            meta.insert("generation".to_string(), json!(next_gen));
        }
        bump_resource_version(existing, id);
        let out = existing.clone();
        json_response(StatusCode::OK, &out)
    }

    fn handle_delete(&self, base_path: &str) -> Response<Body> {
        let Some((col, name)) = split_item_path(base_path) else {
            return status_response(StatusCode::NOT_FOUND, "NotFound", "invalid item path");
        };
        let mut guard = self.lock();
        if guard
            .retain_deletes
            .remove(&(col.to_string(), name.to_string()))
        {
            guard.next_id += 1;
            let id = guard.next_id;
            if let Some(existing) = guard.collections.get_mut(col).and_then(|m| m.get_mut(name)) {
                if let Some(meta) = existing.get_mut("metadata").and_then(Value::as_object_mut) {
                    meta.insert(
                        "deletionTimestamp".to_string(),
                        Value::String("2026-12-19T12:00:00Z".to_string()),
                    );
                }
                bump_resource_version(existing, id);
                let out = existing.clone();
                return json_response(StatusCode::OK, &out);
            }
        }
        let removed = guard.collections.get_mut(col).and_then(|m| m.remove(name));
        match removed {
            Some(val) => json_response(StatusCode::OK, &val),
            None => status_response(
                StatusCode::NOT_FOUND,
                "NotFound",
                &format!("{name} not found"),
            ),
        }
    }
}

fn parse_payload(body: &[u8], content_type: &str) -> Result<Value, String> {
    if let Ok(val) = serde_json::from_slice::<Value>(body) {
        return Ok(val);
    }
    if content_type.contains("yaml")
        && let Ok(text) = std::str::from_utf8(body)
    {
        return serde_saphyr::from_str::<Value>(text).map_err(|e| e.to_string());
    }
    Err("unparseable request payload".to_string())
}

fn json_merge_patch(target: &mut Value, patch: &Value) {
    if let Value::Object(patch_map) = patch {
        if !target.is_object() {
            *target = Value::Object(Map::new());
        }
        if let Value::Object(target_map) = target {
            for (k, v) in patch_map {
                if v.is_null() {
                    target_map.remove(k);
                } else if let Some(existing) = target_map.get_mut(k) {
                    json_merge_patch(existing, v);
                } else {
                    target_map.insert(k.clone(), v.clone());
                }
            }
        }
    } else {
        *target = patch.clone();
    }
}

fn ensure_object_metadata(val: &mut Value, id: u64) {
    if let Some(obj) = val.as_object_mut() {
        let meta = obj
            .entry("metadata".to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(m) = meta.as_object_mut() {
            if !m
                .get("uid")
                .is_some_and(|u| u.as_str().is_some_and(|s| !s.is_empty()))
            {
                m.insert("uid".to_string(), Value::String(format!("uid-{id}")));
            }
            m.insert("resourceVersion".to_string(), Value::String(id.to_string()));
            if !m.contains_key("generation") {
                m.insert("generation".to_string(), json!(1));
            }
        }
    }
}

fn check_resource_version_conflict(
    existing: &Value,
    incoming: &Value,
    name: &str,
) -> Option<Response<Body>> {
    let incoming_rv = incoming
        .get("metadata")
        .and_then(|m| m.get("resourceVersion"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?;
    let existing_rv = existing
        .get("metadata")
        .and_then(|m| m.get("resourceVersion"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if incoming_rv != existing_rv {
        Some(status_response(
            StatusCode::CONFLICT,
            "Conflict",
            &format!(
                "the object `{name}` has been modified (expected resourceVersion {incoming_rv}, current {existing_rv})"
            ),
        ))
    } else {
        None
    }
}

fn bump_resource_version(val: &mut Value, id: u64) {
    if let Some(meta) = val.get_mut("metadata").and_then(Value::as_object_mut) {
        meta.insert("resourceVersion".to_string(), Value::String(id.to_string()));
    }
}

fn extract_name(val: &Value) -> Option<String> {
    val.get("metadata")?
        .get("name")?
        .as_str()
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn apply_pod_log_params(text: &str, query: &str) -> String {
    let mut tail_lines: Option<usize> = None;
    let mut limit_bytes: Option<usize> = None;
    for pair in query.split('&') {
        if let Some(v) = pair.strip_prefix("tailLines=") {
            tail_lines = v.parse::<usize>().ok();
        } else if let Some(v) = pair.strip_prefix("limitBytes=") {
            limit_bytes = v.parse::<usize>().ok();
        }
    }
    let mut sliced = match tail_lines {
        Some(n) => {
            let has_trailing_nl = text.ends_with('\n');
            let lines: Vec<&str> = text.lines().collect();
            let start = lines.len().saturating_sub(n);
            let mut out = lines[start..].join("\n");
            if has_trailing_nl && !lines[start..].is_empty() {
                out.push('\n');
            }
            out
        }
        None => text.to_string(),
    };
    if let Some(max_b) = limit_bytes
        && sliced.len() > max_b
    {
        let mut end = max_b;
        while end > 0 && !sliced.is_char_boundary(end) {
            end -= 1;
        }
        sliced.truncate(end);
    }
    sliced
}

fn parse_pod_log_path(path: &str) -> Option<(String, String)> {
    let rest = path.strip_prefix("/api/v1/namespaces/")?;
    let (ns, tail) = rest.split_once("/pods/")?;
    let pod = tail.strip_suffix("/log")?;
    if ns.is_empty() || pod.is_empty() || pod.contains('/') {
        return None;
    }
    Some((ns.to_string(), pod.to_string()))
}

fn is_collection_path(path: &str) -> bool {
    let segs: Vec<&str> = path.trim_start_matches('/').split('/').collect();
    matches!(
        segs.as_slice(),
        ["api", "v1", _]
            | ["api", "v1", "namespaces", _, _]
            | ["apis", _, _, _]
            | ["apis", _, _, "namespaces", _, _]
    )
}

fn collection_matches_list_path(stored_col: &str, requested_col: &str) -> bool {
    if stored_col == requested_col {
        return true;
    }
    let req_segs: Vec<&str> = requested_col.trim_start_matches('/').split('/').collect();
    let st_segs: Vec<&str> = stored_col.trim_start_matches('/').split('/').collect();
    match (req_segs.as_slice(), st_segs.as_slice()) {
        (["api", "v1", plural], ["api", "v1", "namespaces", _, s_plural]) => plural == s_plural,
        (["apis", g, v, plural], ["apis", sg, sv, "namespaces", _, s_plural]) => {
            g == sg && v == sv && plural == s_plural
        }
        _ => false,
    }
}

fn split_item_path(path: &str) -> Option<(&str, &str)> {
    if is_collection_path(path) {
        return None;
    }
    let (col, name) = path.rsplit_once('/')?;
    if is_collection_path(col) && !name.is_empty() {
        Some((col, name))
    } else {
        None
    }
}

fn namespace_from_collection(col: &str) -> Option<&str> {
    let segs: Vec<&str> = col.trim_start_matches('/').split('/').collect();
    match segs.as_slice() {
        ["api", "v1", "namespaces", ns, _] => Some(*ns),
        ["apis", _g, _v, "namespaces", ns, _] => Some(*ns),
        _ => None,
    }
}

fn list_api_version(col: &str) -> String {
    let segs: Vec<&str> = col.trim_start_matches('/').split('/').collect();
    match segs.as_slice() {
        ["api", ver, ..] => (*ver).to_string(),
        ["apis", group, ver, ..] => format!("{group}/{ver}"),
        _ => "v1".to_string(),
    }
}

fn parse_label_selector(query: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for pair in query.split('&') {
        if let Some(raw_val) = pair.strip_prefix("labelSelector=") {
            let decoded = percent_decode(raw_val);
            for expr in decoded.split(',') {
                if let Some((k, v)) = expr.split_once('=') {
                    out.push((k.trim().to_string(), v.trim().to_string()));
                }
            }
        }
    }
    out
}

fn matches_label_selector(obj: &Value, selector: &[(String, String)]) -> bool {
    if selector.is_empty() {
        return true;
    }
    let Some(labels) = obj
        .get("metadata")
        .and_then(|m| m.get("labels"))
        .and_then(Value::as_object)
    else {
        return false;
    };
    selector
        .iter()
        .all(|(k, v)| labels.get(k).and_then(Value::as_str) == Some(v.as_str()))
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

const fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn json_response(code: StatusCode, payload: &Value) -> Response<Body> {
    let bytes = serde_json::to_vec(payload).unwrap_or_default();
    Response::builder()
        .status(code)
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(Body::from(bytes))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn text_response(code: StatusCode, text: &str) -> Response<Body> {
    Response::builder()
        .status(code)
        .header(http::header::CONTENT_TYPE, "text/plain; charset=utf-8")
        .body(Body::from(text.as_bytes().to_vec()))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn status_response(code: StatusCode, reason: &str, message: &str) -> Response<Body> {
    let body = json!({
        "apiVersion": "v1",
        "kind": "Status",
        "status": "Failure",
        "message": message,
        "reason": reason,
        "code": code.as_u16(),
    });
    json_response(code, &body)
}
