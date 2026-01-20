
using Flux, BenchmarkTools

# Setup
in_features = 10
out_features = 10
seq_len = 1000
batch_size = 32

cell = LSTMCell(in_features => out_features)
rnn = Recurrence(cell, return_state=true)

x = rand(Float32, in_features, seq_len, batch_size)

println("Benchmarking Recurrence with seq_len=$seq_len")

@btime rnn($x)
