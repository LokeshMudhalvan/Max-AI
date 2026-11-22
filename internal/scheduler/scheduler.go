package scheduler

import "github.com/lokeshMudhalvan/Max-AI/internal/workload"

// Orchestrates the inference jobs
type Scheduler interface {
	// Method to schedule a new inference job
	New(workload.InferenceJob) error
	// Method to preempt an inference job
	Preempt()
}
