#include "ANN.hpp"
#include <iostream>
#include <stdexcept>

static Module *make_activation(const std::string &name)
{
    if (name == "relu")
        return new ReLU();
    if (name == "sigmoid")
        return new Sigmoid();
    if (name == "tanh")
        return new Tanh();
    throw std::invalid_argument("Unsupported hidden activation: " + name);
}

ANN::ANN(const std::vector<int> &layer_dims,
         const std::string &optimizer_type,
         float learning_rate,
         const std::string &hidden_activation)
    : optimizer(nullptr)
{
    if (layer_dims.size() < 2)
        throw std::invalid_argument("ANN needs at least input and output dims");

    for (size_t i = 0; i + 1 < layer_dims.size(); i++)
        layers.push_back(new linear(layer_dims[i], layer_dims[i + 1]));

    for (size_t i = 0; i + 1 < layer_dims.size() - 1; i++)
        activations.push_back(make_activation(hidden_activation));

    std::vector<Tensor *> params;
    for (linear *L : layers)
    {
        params.push_back(L->weights);
        params.push_back(L->bias);
    }

    if (optimizer_type == "SGD")
        optimizer = new SGD_NoMomentum(params, learning_rate);
    else if (optimizer_type == "SGD_Momentum")
        optimizer = new SGD(params, learning_rate, 0.9f);
    else if (optimizer_type == "Adam")
        optimizer = new Adam(params, learning_rate);
    else if (optimizer_type == "RMSProp")
        optimizer = new RMSProp(params, learning_rate);
    else if (optimizer_type == "Adagrad")
        optimizer = new Adagrad(params, learning_rate);
    else
    {
        for (linear *L : layers)
            delete L;
        for (Module *a : activations)
            delete a;
        throw std::invalid_argument("Unsupported optimizer type: " + optimizer_type);
    }
}

ANN::~ANN()
{
    delete optimizer;
    for (linear *L : layers)
        delete L;
    for (Module *a : activations)
        delete a;

    for (Tensor *t : last_intermediates)
        delete t;
}

Tensor *ANN::forward(Tensor *input)
{
    for (Tensor *t : last_intermediates)
        delete t;
    last_intermediates.clear();

    Tensor *x = input;
    for (size_t i = 0; i < layers.size(); i++)
    {
        x = layers[i]->forward(x);
        last_intermediates.push_back(x); // pre-activation
        if (i < activations.size())
        {
            x = activations[i]->forward(x);
            last_intermediates.push_back(x); // post-activation
        }
    }
    return x; // logits of the output layer
}

float ANN::fit(Tensor *inputs, Tensor *targets, int epochs, int print_every)
{
    float final_loss = 0.0f;
    const bool binary = (output_dim() == 1);

    for (int i = 0; i < epochs; i++)
    {
        Tensor *logits = forward(inputs); // fills last_intermediates
        Tensor *probs = binary ? logits->sigmoid() : logits->softmax();
        Tensor *loss = binary ? probs->binary_cross_entropy_loss(targets)
                              : probs->cross_entropy_loss(targets);

        optimizer->zero_grad();
        loss->backward();
        optimizer->step();

        final_loss = loss->data(0, 0);

        delete loss;
        delete probs;
        for (Tensor *t : last_intermediates)
            delete t;
        last_intermediates.clear();

        if (print_every > 0 && i % print_every == 0)
            std::cout << "Epoch " << i << ", Loss: " << final_loss << std::endl;
    }
    return final_loss;
}

Tensor *ANN::predict_proba(Tensor *input)
{
    const bool binary = (output_dim() == 1);

    Tensor *logits = forward(input);
    Tensor *probs = binary ? logits->sigmoid() : logits->softmax();

    // Detached copy: safe to return after freeing the forward graph
    Tensor *out = new Tensor(probs->data);
    delete probs;
    for (Tensor *t : last_intermediates)
        delete t;
    last_intermediates.clear();
    return out;
}

Tensor *ANN::predict(Tensor *input)
{
    Tensor *probs = predict_proba(input);
    Tensor *predictions = new Tensor(probs->rows(), 1);

    for (int i = 0; i < probs->rows(); i++)
    {
        if (probs->cols() == 1)
        {
            (*predictions)(i, 0) = ((*probs)(i, 0) >= 0.5f) ? 1.0f : 0.0f;
        }
        else
        {
            int idx;
            probs->data.row(i).maxCoeff(&idx);
            (*predictions)(i, 0) = static_cast<float>(idx);
        }
    }

    delete probs;
    return predictions;
}

std::vector<Tensor *> ANN::parameters()
{
    std::vector<Tensor *> params;
    for (linear *L : layers)
    {
        params.push_back(L->weights);
        params.push_back(L->bias);
    }
    return params;
}
