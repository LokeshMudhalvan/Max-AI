package workload

// Used to determine the priority of a job
type PriorityClass int

// Priority class constants are just place holders, might change the names in the future
const (
	PriorityLow PriorityClass = iota
	PriorityMedium
	PriorityHigh
	PriorityCritical
)
