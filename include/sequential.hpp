#pragma
#include "module.hpp"
#include <vector>

class Sequential : public Module
{
    std::vector<Module *> layers;

public:
    Sequential() = default;
    Sequential(const Sequential &) = delete;
    Sequential &operator=(const Sequential &) = delete;

    ~Sequential()
    {
        for (Module *layer : layers)
        {
            delete layer;
        }
    }

    Sequential &add(Module *layer)
    {
        layers.push_back(layer);
        return *this;
    }

    Tensor *forward(Tensor *input) override
    {
        Tensor *x = input;
        for (Module *l : layers)
        {
            x = l->forward(x);
        }
        return x;
    }

    std::vector<Tensor *> parameters() override
    {
        std::vector<Tensor *> all;
        for (Module *l : layers)
        {
            std::vector<Tensor *> p = l->parameters();
            all.insert(all.end(), p.begin(), p.end());
        }
        return all;
    }
};