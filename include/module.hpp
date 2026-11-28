#pragma once
#include "tensor.hpp"
#include <vector>

class Module
{
public:
    virtual Tensor *forward(Tensor *input) = 0;
    virtual std::vector<Tensor *> parameters() { return {}; };
    virtual ~Module() = default;
};

class ReLU : public Module
{
public:
    Tensor *forward(Tensor *input) override { return input->relu(); }
};
class Sigmoid : public Module
{
public:
    Tensor *forward(Tensor *input) override { return input->sigmoid(); }
};
class Tanh : public Module
{
public:
    Tensor *forward(Tensor *input) override { return input->tanh(); }
};
