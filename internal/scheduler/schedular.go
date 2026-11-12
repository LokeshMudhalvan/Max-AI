package scheduler

// Orchestrates the inference jobs
type Scheduler interface {
	// Method to schedule a new inference job
	New()
	// Method to preempt an inference job
	Preempt()
}
