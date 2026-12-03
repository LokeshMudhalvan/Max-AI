package inference

import (
	"errors"
	"os"

	"github.com/lokeshMudhalvan/Max-AI/internal/requests"
)

var ErrInvalidEngine = errors.New("invalid inference engine")

// Runs the inference jobs through various inference engines
type InferenceEngine interface {
	// Method to stop inference engine
	Stop()
	// Method to view the status/progress of inference
	Status()
	// Method to check if the engine is already running the model from a given model path
	IsModelRunning(string) bool
	// Method to start running a model server
	StartModel(requests.EngineOpts) error
	// Method to stop the running model
	StopModel(string) error
	// Method to get all models running on the engine
	GetAllModels() []string
}

type EngineCreator interface {
	// Method to instantiate the required inference engine
	CreateEngine() InferenceEngine
}

type ModelServer struct {
	Name    string
	Process *os.Process
	host    string
	port    int
}

func NewModelServer(name string, process *os.Process, host string, port int) ModelServer {
	return ModelServer{
		Name:    name,
		Process: process,
		host:    host,
		port:    port,
	}
}

func GetInferenceEngine(engine string) (InferenceEngine, error) {
	factory, ok := engines[engine]
	if !ok {
		return nil, ErrInvalidEngine
	}
	return factory.CreateEngine(), nil
}
