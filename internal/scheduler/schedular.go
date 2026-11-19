package scheduler

// Orchestrates the inference jobs
type Scheduler interface {
	// Method to schedule a new inference job
	New() error
	// Method to preempt an inference job
	Preempt()
}
