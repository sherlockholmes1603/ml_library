#ifndef ANN_HPP
#define ANN_HPP

#include "linear.hpp"
#include "optimizer.hpp"
#include "module.hpp"
#include <vector>
#include <string>

// A simple MLP: stack of linear layers, each (except the last) followed by a
// hidden activation. Output layer is raw logits; use fit() for training.
//
// Memory model (deliberately manual, matching the rest of the library):
// forward() records every intermediate tensor it creates in
// last_intermediates. Both fit() and predict_proba() delete them explicitly
// after use, so no epoch leaks. Callers of forward() don't free intermediates
// themselves — the next forward() call clears them.
class ANN
{
    std::vector<linear *> layers;     // owns all layers
    std::vector<Module *> activations; // one per hidden layer
    Optimizer *optimizer;
    std::vector<Tensor *> last_intermediates;

public:
    ANN(const std::vector<int> &layer_dims,
        const std::string &optimizer_type = "Adam",
        float learning_rate = 0.01f,
        const std::string &hidden_activation = "relu");
    ~ANN();

    // One full forward pass. Returns raw logits of the output layer.
    Tensor *forward(Tensor *input);

    float fit(Tensor *inputs, Tensor *targets, int epochs = 500, int print_every = 100);

    Tensor *predict_proba(Tensor *input); // sigmoid (binary) or softmax (multiclass)
    Tensor *predict(Tensor *input);       // class index per row

    std::vector<Tensor *> parameters();
    int output_dim() const { return layers.back()->weights->cols(); }

    const std::vector<linear *> &get_layers() { return layers; } // for tests
};

#endif // ANN_HPP
