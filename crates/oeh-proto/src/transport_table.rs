//! `decision.transport` 的传输表（协议 R13.4）：复审老师有哪些传输、各自的能力。
//!
//! 传输词汇只在 Python 的 Service Definition（`oeh_policy.decision.transport_service`）里定义一次；
//! `scripts/plugins/gen-plugin-graph.py` 把它导出成 `crates/oeh-proto/generated/decision-transports.json`
//! （`oeh.decision_transports.v2`，CI 的 `--check` 保证它和 Python 一致）。这里在**构建期**用
//! `include_str!` 把那份 JSON 编进二进制，再用 serde 解析：内核的行为只取决于它的源提交，不会在节点
//! 上用 PYTHONPATH 覆盖启动时，二进制配上另一棵树的表（协议开放问题 10，2026-11-11 裁定；先例是
//! `oeh-brain` 测试里 `include_str!` 的 `providers/default.yaml`）。表一变，内核就要重编。
//!
//! 每一层都 `deny_unknown_fields`：Python 那边加了字段或能力键而 Rust 没跟上，本 crate 的测试就红
//! （表在 `crates/` 下，改它必然触发 CI 的 rust 作业），不会静默忽略。
//!
//! 现在的使用者：`oeh-brain` 的 `brain-teacher` 行按 [`Capabilities::brain_channel`] 决定哪些传输能走
//! brain 通道，不再手写名单。

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

/// 表的 schema；Python 生成器的 `TRANSPORTS_SCHEMA`。
pub const SCHEMA: &str = "oeh.decision_transports.v2";

/// 编进二进制的那份表（构建期读入，运行期不读文件）。
pub const TABLE_JSON: &str = include_str!("../generated/decision-transports.json");

/// 一个传输的能力：Python Provider 的 `CAPABILITIES`，14 个锁定键（`transport_service.CAPABILITY_KEYS`）。
/// 字符串能力在 [`TransportTable::unknown`] 里为 `null`，所以是 `Option`。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Capabilities {
    pub method: Option<String>,
    pub credential: Option<String>,
    pub default_base_url: Option<String>,
    pub requires_base_url: bool,
    pub effort_scale: Option<String>,
    pub billed_per_token: bool,
    /// `review.teacher.channel: brain` 能跑这个传输（`oeh-brain` 的 `brain-teacher` 行实现了它）。
    pub brain_channel: bool,
    pub token_budget: bool,
    pub bounded_input: bool,
    pub exact_replay_retry: bool,
    pub pending_image_packets: bool,
    pub unbounded_timeout: bool,
    pub prestart: bool,
    pub thread_history: bool,
}

/// 表里的一个传输（v2：每个传输都是一行，`row`、`module` 恒为字符串）。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transport {
    pub name: String,
    /// 清单行 id：`row_prefix` + `name`。
    pub row: String,
    /// Python Provider 的限定模块名。
    pub module: String,
    pub capabilities: Capabilities,
}

/// Service Definition 模块在哪。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Definition {
    pub module: String,
    pub file: String,
}

/// 整张表（`oeh.decision_transports.v2`）。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransportTable {
    pub schema: String,
    pub generator: String,
    pub protocol: String,
    pub service: String,
    pub definition: Definition,
    pub row_prefix: String,
    /// 没写 `api` 时的传输。
    pub default: String,
    pub capability_keys: Vec<String>,
    pub boolean_capabilities: Vec<String>,
    pub effort_scales: BTreeMap<String, Vec<String>>,
    pub provider_api: Vec<String>,
    pub lifecycle: Vec<String>,
    pub class_entry: String,
    /// 表里没有的名字读到的能力：什么都不允许（Python 的 `UNKNOWN`）。
    pub unknown: Capabilities,
    /// 按注册表顺序。
    pub transports: Vec<Transport>,
}

impl TransportTable {
    /// 解析并检查一份表：schema 对、名字不重复、行 id 是前缀加名字、默认传输在表里。
    pub fn parse(text: &str) -> Result<Self, String> {
        let table: Self = match serde_json::from_str(text) {
            Ok(table) => table,
            Err(e) => return Err(format!("decision.transport table: {e}")),
        };
        if table.schema != SCHEMA {
            return Err(format!(
                "decision.transport table: schema {} is not {SCHEMA}",
                table.schema
            ));
        }
        for (i, transport) in table.transports.iter().enumerate() {
            let earlier = &table.transports[..i];
            if earlier.iter().any(|t| t.name == transport.name) {
                return Err(format!(
                    "decision.transport table: transport {} is listed twice",
                    transport.name
                ));
            }
            if transport.row != format!("{}{}", table.row_prefix, transport.name) {
                return Err(format!(
                    "decision.transport table: transport {} has row {}",
                    transport.name, transport.row
                ));
            }
        }
        if table.transport(&table.default).is_none() {
            return Err(format!(
                "decision.transport table: the default {} is not a transport",
                table.default
            ));
        }
        Ok(table)
    }

    /// 名字为 `name` 的传输。
    pub fn transport(&self, name: &str) -> Option<&Transport> {
        self.transports.iter().find(|t| t.name == name)
    }

    /// 一个名字的能力；表里没有的名字读到 [`Self::unknown`]（Python `transport_service.capabilities`）。
    pub fn capabilities(&self, name: &str) -> &Capabilities {
        match self.transport(name) {
            Some(transport) => &transport.capabilities,
            None => &self.unknown,
        }
    }

    /// 能力满足 `pred` 的传输名，按表的顺序（Python `transport_service.having`）。
    pub fn having(&self, pred: impl Fn(&Capabilities) -> bool) -> Vec<&str> {
        let found = self.transports.iter().filter(|t| pred(&t.capabilities));
        found.map(|t| t.name.as_str()).collect()
    }
}

/// 编进二进制的传输表，第一次调用时解析一次。解析失败（只有提交了坏表才会，本 crate 的测试先挡住）
/// 时返回错误文本，由调用方当成配置错误报出，内核不 panic。
pub fn decision_transports() -> Result<&'static TransportTable, &'static str> {
    static TABLE: OnceLock<Result<TransportTable, String>> = OnceLock::new();
    let table = TABLE.get_or_init(|| TransportTable::parse(TABLE_JSON));
    table.as_ref().map_err(String::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    #[test]
    fn the_compiled_table_parses() {
        let table = decision_transports().expect("the committed table parses");
        assert_eq!(table.schema, SCHEMA);
        assert_eq!(table.service, "decision.transport");
        assert!(table.transport(&table.default).is_some());
    }

    /// 每个传输和 `unknown` 都恰好带着 `capability_keys` 那 14 个键（`Option` 字段缺了 serde 也会放行，
    /// 这里按原始 JSON 查），值为布尔的恰好是 `boolean_capabilities`；结构体的字段也恰好是这些键。
    #[test]
    fn every_capability_object_has_exactly_the_locked_keys() {
        let table = decision_transports().unwrap();
        let raw: Value = serde_json::from_str(TABLE_JSON).unwrap();
        let mut want: Vec<&String> = table.capability_keys.iter().collect();
        want.sort_unstable();
        let transports = raw["transports"].as_array().unwrap();
        let mut objects: Vec<&Value> = transports.iter().map(|t| &t["capabilities"]).collect();
        objects.push(&raw["unknown"]);
        for object in objects {
            let object = object.as_object().unwrap();
            let mut found: Vec<&String> = object.keys().collect();
            found.sort_unstable();
            assert_eq!(found, want);
            for (key, value) in object {
                let boolean = table.boolean_capabilities.contains(key);
                assert_eq!(value.is_boolean(), boolean, "{key}");
            }
        }
        let unknown = serde_json::to_value(&table.unknown).unwrap();
        let mut fields: Vec<&String> = unknown.as_object().unwrap().keys().collect();
        fields.sort_unstable();
        assert_eq!(fields, want);
    }

    #[test]
    fn an_unknown_name_reads_the_unknown_capabilities() {
        let table = decision_transports().unwrap();
        for name in ["", "nope", "decision.transport.codex_app_server"] {
            assert_eq!(table.capabilities(name), &table.unknown, "{name:?}");
        }
        assert!(!table.unknown.brain_channel);
        assert!(table.unknown.method.is_none());
    }

    /// 共用夹具，Python 的 `test_decision_transport_fixtures.py` 读同一份（协议 R13.4）。
    const FIXTURE: &str = include_str!("../fixtures/decision_transport/brain_channel.json");

    /// 夹具里每个 `api` 读到哪个传输的能力（`transport` 为 `null` 即 `unknown`），`brain_channel` 与
    /// 表一致；夹具按表的顺序列出每个传输，表里加了传输就要补夹具。
    #[test]
    fn the_shared_fixture_reads_the_table() {
        let table = decision_transports().unwrap();
        let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
        let mut named = Vec::new();
        for case in fixture["cases"].as_array().unwrap() {
            let expected = match case["transport"].as_str() {
                Some(name) => &table.transport(name).unwrap().capabilities,
                None => &table.unknown,
            };
            named.extend(case["transport"].as_str());
            let admitted = case["brain_channel"].as_bool().unwrap();
            assert_eq!(expected.brain_channel, admitted, "{case}");
            // `api` 不是字符串的条目只用在 brain 通道的放行检查（oeh-brain）。
            if let Some(api) = case["api"].as_str() {
                assert_eq!(table.capabilities(api), expected, "{api:?}");
            }
        }
        assert_eq!(named, table.having(|_| true));
    }

    /// 改坏一处（在 `parent` 指向的对象里写 `key`），解析就拒绝，报错里有 `needle`。
    #[test]
    fn a_malformed_table_is_refused() {
        let good: Value = serde_json::from_str(TABLE_JSON).unwrap();
        let first = good["transports"][0]["name"].clone();
        let edits = [
            ("", "schema", json!("v1"), "schema"),
            ("/transports/0", "source", json!("row"), "source"),
            ("/unknown", "new_key", json!(true), "new_key"),
            ("/transports/1", "name", first, "twice"),
            ("/transports/0", "row", json!("x"), "has row"),
            ("", "default", json!("nope"), "default"),
        ];
        for (parent, key, value, needle) in edits {
            let mut table = good.clone();
            let object = table.pointer_mut(parent).unwrap().as_object_mut().unwrap();
            object.insert(key.to_string(), value);
            let text = table.to_string();
            let err = TransportTable::parse(&text).expect_err(needle);
            assert!(err.contains(needle), "{err}");
        }
        assert!(TransportTable::parse(&good.to_string()).is_ok());
    }
}
