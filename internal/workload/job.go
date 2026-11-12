package workload

import "time"

// Represents a single inferenceJob
type InferenceJob struct {
	uuid        string
	memoryUsage int
	uptime      time.Duration
	priority    PriorityClass
}
