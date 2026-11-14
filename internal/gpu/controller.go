package gpu

// The interface that exposes high level GPU API
type GPUController interface {
	// Method to get all GPU Instances
	GetInstances() []Instance
	// Method to close the GPUController
	Close() error
}
