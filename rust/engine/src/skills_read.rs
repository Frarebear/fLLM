//! Reading skills for the coding agent: the `skill` tool (list and read) and the index
//! of available skills for the system prompt.
//!
//! A skill is a folder with a `SKILL.md` (the format of `fllm-rs skills` and of the
//! agentskills.io standard). Skills of the project hide a user skill of the same name.
//! Only reading lives here: writing a skill is an explicit act (the Studio skills pane,
//! `fllm-rs skills`, or `--propose-skills` of `fllm-rs agent`, which asks before saving
//! unless `--auto-skills` is given).
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const MAX_SKILL_BYTES: usize = 64 * 1024;
const MAX_READ_CHARS: usize = 20_000;

fn clip_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_owned();
    }
    let cut: String = text.chars().take(max.saturating_sub(1)).collect();
    format!("{}…", cut.trim_end())
}

/// Where one skill lives: the project folder (scope `workspace`) or the Studio folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillRef {
    pub name: String,
    pub scope: String,
    pub workspace: String,
}

impl SkillRef {
    pub fn user(name: &str) -> SkillRef {
        SkillRef { name: name.to_owned(), scope: "user".into(), workspace: String::new() }
    }
    pub fn workspace(name: &str, folder: &str) -> SkillRef {
        SkillRef { name: name.to_owned(), scope: "workspace".into(), workspace: folder.to_owned() }
    }
    pub fn dir(&self, studio: &Path) -> PathBuf {
        if self.scope == "workspace" {
            Path::new(&self.workspace).join(".fllm").join("skills").join(&self.name)
        } else {
            studio.join("skills").join(&self.name)
        }
    }
    pub fn file(&self, studio: &Path) -> PathBuf {
        self.dir(studio).join("SKILL.md")
    }
    pub fn read(&self, studio: &Path) -> Result<String, String> {
        std::fs::read_to_string(self.file(studio)).map_err(|_| format!("no {} skill named '{}'", self.scope, self.name))
    }
}

/// One installed skill.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillInfo {
    pub skill: SkillRef,
    pub description: String,
    pub when: String,
}

/// The skills of the user and of `workspace`; a skill of the project hides a skill of the
/// same name of the user. Sorted by name.
pub fn list_skills(studio: &Path, workspace: Option<&Path>) -> Vec<SkillInfo> {
    let mut out: Vec<SkillInfo> = Vec::new();
    let mut add = |scope: &str, root: PathBuf, workspace: Option<&Path>| {
        for dir in crate::skills_cli::find_skills(&root) {
            let Some(name) = dir.file_name().and_then(|n| n.to_str()).map(str::to_owned) else { continue };
            if !crate::agent_cli::valid_session_name(&name) || out.iter().any(|s| s.skill.name == name) {
                continue;
            }
            let text = std::fs::read_to_string(dir.join("SKILL.md")).unwrap_or_default();
            if text.len() > MAX_SKILL_BYTES {
                continue;
            }
            let (_, description, when) = crate::skills_cli::read_meta(&text);
            let skill = match (scope, workspace) {
                ("workspace", Some(w)) => SkillRef::workspace(&name, &w.display().to_string()),
                _ => SkillRef::user(&name),
            };
            out.push(SkillInfo { skill, description, when });
        }
    };
    if let Some(w) = workspace {
        add("workspace", w.join(".fllm").join("skills"), Some(w));
    }
    add("user", studio.join("skills"), None);
    out.sort_by(|a, b| a.skill.name.cmp(&b.skill.name));
    out
}

/// The schema of the `skill` tool.
pub fn skill_tool_schema() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "skill",
            "description": "Skills are saved step-by-step procedures. action \"list\" shows their names and descriptions, action \"read\" returns one skill by name. When the task matches a skill, read it first and follow it.",
            "parameters": {"type": "object", "properties": {
                "action": {"type": "string", "enum": ["list", "read"]},
                "name": {"type": "string", "description": "The skill to read."}
            }, "required": ["action"]}
        },
        "permission": "read"
    })
}

/// Runs the `skill` tool. A skill of the project hides a skill of the user with the same name.
pub fn skill_tool(studio: &Path, workspace: Option<&Path>, args: &Value) -> Result<String, String> {
    let skills = list_skills(studio, workspace);
    match args["action"].as_str().unwrap_or("list") {
        "list" => Ok(if skills.is_empty() {
            "No skills yet.".to_owned()
        } else {
            skills
                .iter()
                .map(|s| {
                    format!(
                        "{}: {}{}",
                        s.skill.name,
                        s.description,
                        if s.when.is_empty() { String::new() } else { format!(" (use when: {})", s.when) }
                    )
                })
                .collect::<Vec<_>>()
                .join("\n")
        }),
        "read" => {
            let name = args["name"].as_str().ok_or("'name' is missing")?;
            let s = skills.iter().find(|s| s.skill.name == name).ok_or_else(|| format!("no skill named '{name}'"))?;
            Ok(clip_chars(&s.skill.read(studio)?, MAX_READ_CHARS))
        }
        other => Err(format!("action must be list or read, not '{other}'")),
    }
}

/// The system prompt part that names the skills: one line each, capped.
pub fn skills_index(skills: &[SkillInfo], max_chars: usize) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "Skills are saved step-by-step procedures. When the task matches one, call the skill tool with action \"read\" and its name first, then follow it. Available skills:\n",
    );
    let mut shown = 0;
    for s in skills.iter().take(40) {
        let line = format!(
            "- {}: {}{}\n",
            s.skill.name,
            clip_chars(&s.description, 120),
            if s.when.is_empty() { String::new() } else { format!(" (use when: {})", clip_chars(&s.when, 100)) }
        );
        if out.len() + line.len() > max_chars {
            break;
        }
        out.push_str(&line);
        shown += 1;
    }
    if shown < skills.len() {
        out.push_str(&format!("({} more: call the skill tool with action \"list\")\n", skills.len() - shown));
    }
    out.trim_end().to_owned()
}

/// A backend that adds the `skill` tool and the skill index to a plain connection.
/// Everything else passes through unchanged.
pub struct SkillBackend<'a> {
    inner: &'a mut crate::agent_cli::HttpBackend,
    studio: PathBuf,
    workspace: PathBuf,
    skills: bool,
}

impl<'a> SkillBackend<'a> {
    pub(crate) fn new(inner: &'a mut crate::agent_cli::HttpBackend, studio: &Path, workspace: &Path, skills: bool) -> SkillBackend<'a> {
        SkillBackend { inner, studio: studio.to_path_buf(), workspace: workspace.to_path_buf(), skills }
    }

    pub(crate) fn http(&mut self) -> &mut crate::agent_cli::HttpBackend {
        self.inner
    }
}

impl crate::agent_cli::Backend for SkillBackend<'_> {
    fn tools(&mut self) -> Result<Vec<Value>, String> {
        let mut tools = self.inner.tools()?;
        if self.skills && !list_skills(&self.studio, Some(&self.workspace)).is_empty() {
            tools.push(skill_tool_schema());
        }
        Ok(tools)
    }

    fn complete(&mut self, body: Value) -> Result<Value, String> {
        self.inner.complete(body)
    }

    fn run_tool(&mut self, name: &str, args: &Value) -> Result<String, String> {
        if name == "skill" && self.skills {
            return skill_tool(&self.studio, Some(&self.workspace), args);
        }
        self.inner.run_tool(name, args)
    }

    fn instructions(&mut self) -> Result<Value, String> {
        let mut answer = self.inner.instructions().unwrap_or_else(|_| json!({}));
        if !answer.is_object() {
            answer = json!({});
        }
        if self.skills {
            let skills = list_skills(&self.studio, Some(&self.workspace));
            let index = skills_index(&skills, 1800);
            if !index.is_empty() {
                answer["skills"] = json!(index);
            }
        }
        Ok(answer)
    }

    fn switch_folder(&mut self, folder: &str) -> Result<(), String> {
        self.inner.switch_folder(folder)
    }

    fn fire_hook(&mut self, event: &str, tool: &str, args: &Value) -> crate::agent_cli::HookReply {
        self.inner.fire_hook(event, tool, args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn add_skill(studio: &Path, name: &str, body: &str) {
        let dir = studio.join("skills").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("SKILL.md"), format!("---\nname: {name}\ndescription: Build the project\nwhen: the user asks to build\n---\n{body}\n")).unwrap();
    }

    #[test]
    fn listing_reading_and_the_index_follow_the_files() {
        let dir = std::env::temp_dir().join(format!("fllm-skills-read-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())));
        let _ = std::fs::remove_dir_all(&dir);
        let studio = dir.join("studio");
        add_skill(&studio, "build", "run make");
        add_skill(&studio, "deploy", "ship it");
        // a project skill hides the user skill of the same name
        let ws = dir.join("ws");
        let pdir = ws.join(".fllm").join("skills").join("build");
        std::fs::create_dir_all(&pdir).unwrap();
        std::fs::write(pdir.join("SKILL.md"), "---\nname: build\ndescription: Project build\n---\nproject steps\n").unwrap();

        let skills = list_skills(&studio, Some(&ws));
        assert_eq!(skills.len(), 2);
        assert_eq!(skills[0].skill.scope, "workspace", "the project skill wins");
        assert!(skill_tool(&studio, Some(&ws), &json!({"action": "list"})).unwrap().contains("build: Project build"));
        assert!(skill_tool(&studio, Some(&ws), &json!({"action": "read", "name": "build"})).unwrap().contains("project steps"));
        assert!(skill_tool(&studio, Some(&ws), &json!({"action": "read", "name": "deploy"})).unwrap().contains("ship it"));
        assert!(skill_tool(&studio, Some(&ws), &json!({"action": "read", "name": "nope"})).is_err());
        assert!(skill_tool(&studio, Some(&ws), &json!({"action": "dance"})).is_err());
        let index = skills_index(&skills, 1800);
        assert!(index.contains("- build: Project build") && index.contains("- deploy: Build the project (use when: the user asks to build)"), "{index}");
        assert_eq!(skills_index(&[], 1800), "");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = PathBuf::new();
    }
}
