package requests

// Used to determine the priority of a job
type PriorityClass int

// Priority class constants are just place holders, might change the names in the future
const (
	PriorityLow PriorityClass = iota
	PriorityMedium
	PriorityHigh
	PriorityCritical
	// The count of currently registered priorities.
	// WARN: Do not add priority classes below PriorityCount.
	PriorityCount
)

// WARN: Currently, if a model already exists, new EngineOpts will not overwrite the previous EngineOpts used.
type InferenceRequest struct {
	// Inference engine opts to be passed
	EngineOpts EngineOpts
	// The prompt to send the model
	Prompt string
	// Optional: Priority of the request. Defaults to medium priority
	Priority PriorityClass
	// Optional: Number of layers to be loaded on to the GPU. By default all layers are loaded onto the GPU
	GPULayers int
	// Optional: To customize context length for the inference job
	Context int
}

type EngineOpts interface {
	// Method to generate the valid arguments to be passed to the inference engine
	GenerateArgs() []string
	// Method to validate required fields are present in the opts
	Validate() error
	// Method to get model path
	GetModelPath() string
}
