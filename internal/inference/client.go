package inference

import (
	"errors"

	"github.com/lokeshMudhalvan/Max-AI/internal/requests"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

var ErrInvalidClient = errors.New("invalid inference client")

type Client interface {
	// method to serve the request
	Serve(workload.InferenceJob) error
}

type ClientCreator interface {
	// Method to instantiate the required inference client
	CreateClient(requests.ClientOpts) Client
}

func GetInferenceClient(client string, opts requests.ClientOpts) (Client, error) {
	factory, ok := clients[client]
	if !ok {
		return nil, ErrInvalidEngine
	}
	return factory.CreateClient(opts), nil
}
