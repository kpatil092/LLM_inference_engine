#include "tokenizer/tokenizer.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <limits>
#include <iostream>

namespace byteflow {

void Tokenizer::load(const std::string& vocab_path) {
    std::ifstream file(vocab_path);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open vocab file: " + vocab_path);
    }

    token_to_id_.clear();
    id_to_token_.clear();
    token_scores_.clear();

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        int id;
        std::string token;
        float score = 0.0f;

        if (ss >> id) {
            ss >> token;
            if (!(ss >> score)) {
                score = 0.0f;
            }
            
            // Unescape spaces (commonly represented as e.g. " " or "_" in vocabulary files)
            // Here, we replace standard representation of space if needed.
            // For general text BPE, spaces are represented explicitly.
            
            if (id >= (int)id_to_token_.size()) {
                id_to_token_.resize(id + 1);
                token_scores_.resize(id + 1);
            }
            id_to_token_[id] = token;
            token_scores_[id] = score;
            token_to_id_[token] = id;
        }
    }
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    if (text.empty()) return {};

    struct Symbol {
        int prev;
        int next;
        std::string str;
    };

    std::vector<Symbol> symbols;
    symbols.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        Symbol s;
        s.prev = static_cast<int>(i) - 1;
        s.next = static_cast<int>(i) + 1;
        s.str = std::string(1, text[i]);
        symbols.push_back(s);
    }
    symbols.back().next = -1;

    auto get_merge_score = [&](const std::string& pair_str) -> float {
        auto it = token_to_id_.find(pair_str);
        if (it != token_to_id_.end()) {
            return token_scores_[it->second];
        }
        return -std::numeric_limits<float>::infinity();
    };

    while (true) {
        float best_score = -std::numeric_limits<float>::infinity();
        int best_sym_idx = -1;

        int curr = 0;
        while (curr != -1) {
            int next_idx = symbols[curr].next;
            if (next_idx != -1) {
                std::string merged = symbols[curr].str + symbols[next_idx].str;
                float score = get_merge_score(merged);
                if (score > best_score) {
                    best_score = score;
                    best_sym_idx = curr;
                }
            }
            curr = next_idx;
        }

        if (best_sym_idx == -1) {
            break;
        }

        int next_idx = symbols[best_sym_idx].next;
        int next_next_idx = symbols[next_idx].next;

        symbols[best_sym_idx].str += symbols[next_idx].str;
        symbols[best_sym_idx].next = next_next_idx;
        if (next_next_idx != -1) {
            symbols[next_next_idx].prev = best_sym_idx;
        }
    }

    std::vector<int> ids;
    int curr = 0;
    while (curr != -1) {
        auto it = token_to_id_.find(symbols[curr].str);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            for (char c : symbols[curr].str) {
                std::string fallback(1, c);
                auto fit = token_to_id_.find(fallback);
                if (fit != token_to_id_.end()) {
                    ids.push_back(fit->second);
                }
            }
        }
        curr = symbols[curr].next;
    }

    return ids;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string text;
    for (int id : ids) {
        if (id >= 0 && id < (int)id_to_token_.size()) {
            text += id_to_token_[id];
        }
    }
    return text;
}

} // namespace byteflow
