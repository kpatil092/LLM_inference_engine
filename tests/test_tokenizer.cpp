#include "tokenizer/tokenizer.hpp"
#include <gtest/gtest.h>
#include <fstream>
#include <cstdio>

using namespace byteflow;

TEST(TokenizerTest, BasicBPE) {
    std::string vocab_path = "test_vocab.txt";
    std::ofstream vocab_file(vocab_path);
    ASSERT_TRUE(vocab_file.is_open());
    
    vocab_file << "0 <unk> 0.0\n";
    vocab_file << "1 <s> 0.0\n";
    vocab_file << "2 </s> 0.0\n";
    vocab_file << "3 h 1.0\n";
    vocab_file << "4 e 1.0\n";
    vocab_file << "5 l 1.0\n";
    vocab_file << "6 o 1.0\n";
    vocab_file << "7 w 1.0\n";
    vocab_file << "8 r 1.0\n";
    vocab_file << "9 d 1.0\n";
    vocab_file << "10 _ 1.0\n";
    vocab_file << "11 he 2.0\n";
    vocab_file << "12 ll 2.5\n";
    vocab_file << "13 lo 2.0\n";
    vocab_file << "14 hell 4.0\n";
    vocab_file << "15 hello 5.0\n";
    vocab_file << "16 wo 2.0\n";
    vocab_file << "17 rl 2.0\n";
    vocab_file << "18 rld 3.0\n";
    vocab_file << "19 world 5.0\n";
    vocab_file.close();

    Tokenizer tokenizer;
    tokenizer.load(vocab_path);

    EXPECT_EQ(tokenizer.vocab_size(), 20);

    std::vector<int> tokens = tokenizer.encode("hello");
    ASSERT_EQ(tokens.size(), 1);
    EXPECT_EQ(tokens[0], 15);

    std::string decoded = tokenizer.decode(tokens);
    EXPECT_EQ(decoded, "hello");

    std::vector<int> tokens_sentence = tokenizer.encode("hello_world");
    ASSERT_EQ(tokens_sentence.size(), 3);
    EXPECT_EQ(tokens_sentence[0], 15);
    EXPECT_EQ(tokens_sentence[1], 10);
    EXPECT_EQ(tokens_sentence[2], 19);

    std::remove(vocab_path.c_str());
}
