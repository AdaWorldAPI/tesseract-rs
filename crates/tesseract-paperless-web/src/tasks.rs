//! The upload queue: one task per upload, so an upload does not hold the
//! browser's request open while the document is recognized.
//!
//! The upload route checks the form, the customer and reads the bytes, then
//! records a task, runs the ingest in the background and answers at once with
//! the task's page. That page refreshes itself while the task runs and forwards
//! to the document when it is done. `/tasks` lists the tasks the caller may
//! see, newest first, the way paperless-ngx's task list does.
//!
//! The board lives in memory: a restart forgets it. Nothing is lost by that:
//! a task that finished left its document in the archive, and one that was
//! running is the upload the restart interrupted, which the S-2 gate lets the
//! user repeat without paying for recognition twice. At most [`CAPACITY`]
//! tasks are kept; past that, the oldest finished one is dropped first.

use std::collections::VecDeque;
use std::sync::Mutex;

use crate::customers::Scope;

/// Most tasks kept. Only finished tasks are dropped to stay under it.
pub const CAPACITY: usize = 500;

/// What became of an upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskStatus {
    /// Recognition and archiving are running.
    Running,
    /// A new document was archived.
    Stored { hash: String },
    /// The archive already held these bytes; nothing was recognized.
    Duplicate { hash: String },
    /// The upload was refused or failed; the message says why.
    Failed { message: String },
}

impl TaskStatus {
    /// The document the task ended on, if any.
    #[must_use]
    pub fn document(&self) -> Option<&str> {
        match self {
            Self::Stored { hash } | Self::Duplicate { hash } => Some(hash),
            Self::Running | Self::Failed { .. } => None,
        }
    }

    /// Whether the task has ended.
    #[must_use]
    pub fn finished(&self) -> bool {
        !matches!(self, Self::Running)
    }
}

/// One upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Task {
    pub id: u64,
    /// The uploaded file's name, or the URL's last segment.
    pub filename: String,
    /// The customer the upload files under; decides who sees the task.
    pub customer: Option<String>,
    pub started_ms: i64,
    pub finished_ms: Option<i64>,
    pub status: TaskStatus,
}

#[derive(Default)]
struct Board {
    next_id: u64,
    /// Oldest first.
    tasks: VecDeque<Task>,
}

/// The tasks of this process.
#[derive(Default)]
pub struct TaskBoard {
    inner: Mutex<Board>,
}

impl TaskBoard {
    fn lock(&self) -> std::sync::MutexGuard<'_, Board> {
        // A panic while holding this lock leaves only a task list behind,
        // never a half-written document, so a poisoned lock is still usable.
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Record a running task and return its id. Ids start at 1 and are never
    /// reused within a process.
    pub fn start(&self, filename: String, customer: Option<String>, now_ms: i64) -> u64 {
        let mut b = self.lock();
        b.next_id += 1;
        let id = b.next_id;
        if b.tasks.len() >= CAPACITY {
            if let Some(i) = b.tasks.iter().position(|t| t.status.finished()) {
                b.tasks.remove(i);
            }
        }
        b.tasks.push_back(Task {
            id,
            filename,
            customer,
            started_ms: now_ms,
            finished_ms: None,
            status: TaskStatus::Running,
        });
        id
    }

    /// Record how a task ended. An unknown id (dismissed meanwhile) is ignored.
    pub fn finish(&self, id: u64, status: TaskStatus, now_ms: i64) {
        let mut b = self.lock();
        if let Some(t) = b.tasks.iter_mut().find(|t| t.id == id) {
            t.status = status;
            t.finished_ms = Some(now_ms);
        }
    }

    /// One task, if the scope covers its customer. A task the caller may not
    /// see is answered like one that does not exist.
    #[must_use]
    pub fn get(&self, id: u64, scope: &Scope) -> Option<Task> {
        self.lock()
            .tasks
            .iter()
            .find(|t| t.id == id && scope.covers(t.customer.as_deref()))
            .cloned()
    }

    /// The tasks the scope covers, newest first.
    #[must_use]
    pub fn visible(&self, scope: &Scope) -> Vec<Task> {
        self.lock()
            .tasks
            .iter()
            .rev()
            .filter(|t| scope.covers(t.customer.as_deref()))
            .cloned()
            .collect()
    }

    /// Remove one finished task the scope covers. `false` when there is no
    /// such task (unknown, not visible, or still running).
    pub fn dismiss(&self, id: u64, scope: &Scope) -> bool {
        let mut b = self.lock();
        let Some(i) = b
            .tasks
            .iter()
            .position(|t| t.id == id && t.status.finished() && scope.covers(t.customer.as_deref()))
        else {
            return false;
        };
        b.tasks.remove(i);
        true
    }

    /// Remove every finished task the scope covers; returns how many.
    pub fn dismiss_finished(&self, scope: &Scope) -> usize {
        let mut b = self.lock();
        let before = b.tasks.len();
        b.tasks
            .retain(|t| !(t.status.finished() && scope.covers(t.customer.as_deref())));
        before - b.tasks.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn customers(c: &[&str]) -> Scope {
        Scope::Customers(c.iter().map(|s| (*s).to_string()).collect::<BTreeSet<_>>())
    }

    #[test]
    fn a_task_runs_then_ends_on_its_document() {
        let b = TaskBoard::default();
        let id = b.start("scan.png".into(), None, 1);
        assert_eq!(
            b.get(id, &Scope::All).expect("task").status,
            TaskStatus::Running
        );
        b.finish(id, TaskStatus::Stored { hash: "ab".into() }, 2);
        let t = b.get(id, &Scope::All).expect("task");
        assert_eq!(t.status.document(), Some("ab"));
        assert_eq!(t.finished_ms, Some(2));
    }

    /// A scoped caller sees the tasks of its own customers and no others, by
    /// id and in the list. Disable: drop the `covers` check in `get`.
    #[test]
    fn a_scoped_caller_sees_only_its_customers_tasks() {
        let b = TaskBoard::default();
        let own = b.start("own".into(), Some("K01".into()), 1);
        let other = b.start("other".into(), Some("K02".into()), 1);
        let unfiled = b.start("unfiled".into(), None, 1);
        let k01 = customers(&["K01"]);
        assert!(b.get(own, &k01).is_some());
        assert!(b.get(other, &k01).is_none());
        assert!(b.get(unfiled, &k01).is_none());
        let ids: Vec<u64> = b.visible(&k01).iter().map(|t| t.id).collect();
        assert_eq!(ids, vec![own]);
        let all: Vec<u64> = b.visible(&Scope::All).iter().map(|t| t.id).collect();
        assert_eq!(all, vec![unfiled, other, own], "newest first");
    }

    /// Only finished, visible tasks are dismissed. Disable: drop the
    /// `finished` check (the running task disappears).
    #[test]
    fn dismissing_keeps_running_and_foreign_tasks() {
        let b = TaskBoard::default();
        let running = b.start("running".into(), Some("K01".into()), 1);
        let done = b.start("done".into(), Some("K01".into()), 1);
        let foreign = b.start("foreign".into(), Some("K02".into()), 1);
        b.finish(
            done,
            TaskStatus::Failed {
                message: "x".into(),
            },
            2,
        );
        b.finish(
            foreign,
            TaskStatus::Failed {
                message: "x".into(),
            },
            2,
        );
        let k01 = customers(&["K01"]);
        assert!(!b.dismiss(running, &k01), "a running task stays");
        assert!(!b.dismiss(foreign, &k01), "another customer's task stays");
        assert_eq!(b.dismiss_finished(&k01), 1);
        let left: Vec<u64> = b.visible(&Scope::All).iter().map(|t| t.id).collect();
        assert_eq!(left, vec![foreign, running]);
    }

    /// Past the capacity the oldest finished task goes, never a running one.
    /// Disable: drop the eviction (the board grows past `CAPACITY`).
    #[test]
    fn the_board_stays_bounded_and_keeps_running_tasks() {
        let b = TaskBoard::default();
        let first = b.start("first".into(), None, 0);
        for i in 0..CAPACITY {
            let id = b.start(format!("{i}"), None, 0);
            b.finish(
                id,
                TaskStatus::Failed {
                    message: "x".into(),
                },
                0,
            );
        }
        let all = b.visible(&Scope::All);
        assert_eq!(all.len(), CAPACITY);
        assert!(all.iter().any(|t| t.id == first), "the running task stays");
    }
}
