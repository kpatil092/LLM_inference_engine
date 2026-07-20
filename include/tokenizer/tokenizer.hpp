#pragma once

#include <string>
#include <vector>
#include <unordered_map>

namespace byteflow {

class Tokenizer {
public:
    Tokenizer() = default;
    ~Tokenizer() = default;

    // Loads vocabulary from a text file (format: "TOKEN_ID TOKEN_STRING SCORE")
    void load(const std::string& vocab_path);

    // Encodes a string into a list of token IDs
    std::vector<int> encode(const std::string& text) const;

    // Decodes a list of token IDs back into a string
    std::string decode(const std::vector<int>& ids) const;

    size_t vocab_size() const { return id_to_token_.size(); }

    int bos_id() const { return bos_id_; }
    int eos_id() const { return eos_id_; }
    int pad_id() const { return pad_id_; }

    void set_special_tokens(int bos, int eos, int pad) {
        bos_id_ = bos;
        eos_id_ = eos;
        pad_id_ = pad;
    }

private:
    std::unordered_map<std::string, int> token_to_id_;
    std::vector<std::string> id_to_token_;
    std::vector<float> token_scores_;

    int bos_id_ = 1;
    int eos_id_ = 2;
    int pad_id_ = 0;
};

} // namespace byteflow
