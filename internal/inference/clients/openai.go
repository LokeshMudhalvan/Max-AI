package clients

import (
	"context"
	"errors"
	"sync"

	"github.com/lokeshMudhalvan/Max-AI/internal/inference"
	"github.com/lokeshMudhalvan/Max-AI/internal/requests"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
)

var (
	openAIClient       *OpenAIClient
	openAIOnce         sync.Once
	ErrBaseURLRequired = errors.New("base url is a required field")
	ErrPromptRequired  = errors.New("prompt is a required field")
)

type OpenAIClient struct {
	client openai.Client
}

type OpenAIClientCreator struct{}

type OpenAIClientOpts struct {
	// Prompt to send the model
	Prompt string
	// Base URL of the model
	BaseURL string
	// Optional: API key for the model
	APIKey string
	// Optional: Temperature for the response
	Temperature float64
}

func (oo *OpenAIClientOpts) ValidateClientOpts() error {
	if oo.BaseURL == "" {
		return ErrBaseURLRequired
	}
	if oo.Prompt == "" {
		return ErrPromptRequired
	}
	return nil
}

func (oo *OpenAIClientOpts) GenerateOptsAndParams() (openai.ChatCompletionNewParams, []option.RequestOption) {
	var options []option.RequestOption
	params := openai.ChatCompletionNewParams{}
	options = append(options, option.WithBaseURL(oo.BaseURL))

	params.Messages = []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage(oo.Prompt),
	}
	if oo.APIKey != "" {
		options = append(options, option.WithAPIKey(oo.APIKey))
	}

	params.Temperature = openai.Float(oo.Temperature)
	return params, options
}

func (oc OpenAIClientCreator) CreateClient() inference.Client {
	return newOpenAIClient()
}

func newOpenAIClient() *OpenAIClient {
	openAIOnce.Do(func() {
		openAIClient = &OpenAIClient{
			client: openai.NewClient(),
		}
	})
	return openAIClient
}

func (o *OpenAIClient) Serve(opts requests.ClientOpts) (string, error) {
	clientOpts := opts.(*OpenAIClientOpts)
	if err := clientOpts.ValidateClientOpts(); err != nil {
		return "", err
	}
	params, options := clientOpts.GenerateOptsAndParams()
	resp, err := o.client.Chat.Completions.New(context.TODO(), params, options...)
	if err != nil {
		return "", err
	}

	return resp.Choices[0].Message.Content, nil
}
