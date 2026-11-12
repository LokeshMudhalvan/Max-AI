package gpu

// Represents a single GPU instance
type Instance interface {
	// List the inference jobs running in the GPU instance
	ListJobs()
	// List the total memory capacity of the GPU instance
	TotalMemory()
	// List the unused memory capacity of the GPU instance
	FreeMemory()
	// List the used memory capacity of the GPU instance
	UsedMemory()
}
