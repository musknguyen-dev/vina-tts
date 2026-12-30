# tinyasr (a copy)

Speech recognition by the authors of <https://github.com/dkaraush/tinyasr>,
commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, under the
[Apache License 2.0](LICENSE).

It is copied here because that repository also holds two gigabytes of models,
which cargo would fetch along with the source.

Changed: the C interface (`ffi.rs`, `lid/ffi.rs`) and the parts for systems
without a standard library (`no_std_runtime.rs`) are left out, with the lines
that name them. The rest is as it was.
