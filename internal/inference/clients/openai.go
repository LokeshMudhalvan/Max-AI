package clients

import (
	"errors"

	"github.com/lokeshMudhalvan/Max-AI/internal/inference"
	"github.com/lokeshMudhalvan/Max-AI/internal/requests"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
)

var ErrBaseURLRequired = errors.New("base url is a required field")

type OpenAIClient struct {
	client *openai.Client
}

type OpenAIClientCreator struct{}

type OpenAIClientOpts struct {
	// Base URL of the model
	BaseURL string
	// Optional: API key for the model
	APIKey string
	// Optional: answers if response has to be streamed
	Stream bool
}

func (oo OpenAIClientOpts) ValidateClientOpts() error {
	if oo.BaseURL == "" {
		return ErrBaseURLRequired
	}
	return nil
}

func (oo OpenAIClientOpts) GenerateOptsAndParams() (openai.ChatCompletionNewParams, []option.RequestOption) {
}

func (oc OpenAIClientCreator) CreateClient(opts requests.ClientOpts) inference.Client {
	return newOpenAIClient(opts)
}

func newOpenAIClient(opts requests.ClientOpts) *OpenAIClient {
	openai.NewClient()
	return &OpenAIClient{}
}

func (o *OpenAIClient) Serve(workload.InferenceJob) error {
	return nil
}
