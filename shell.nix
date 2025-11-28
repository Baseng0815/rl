let
  pkgs = import(fetchTarball("https://github.com/NixOS/nixpkgs/tarball/nixos-25.05")) {};
  overrides = (builtins.fromTOML (builtins.readFile ./rust-toolchain.toml));
  libPath = with pkgs; lib.makeLibraryPath [
    libGL
    libxkbcommon
    wayland
    zlib
    stdenv.cc.cc
    cudatoolkit
  ];
in pkgs.mkShell {
  buildInputs = with pkgs; [
    cmake
    clang
    rustup
    llvmPackages.bintools
    python3
    cudatoolkit

    zlib
  ];
  shellHook = ''
    export PATH=$PATH:''${CARGO_HOME:-~/.cargo}/bin
    export PATH=$PATH:''${RUSTUP_HOME:-~/.rustup}/toolchains/$RUSTC_VERSION-x86_64-unknown-linux-gnu/bin/
    export RUSTC_VERSION=overrides.toolchain.channel
    export LD_LIBRARY_PATH="${libPath}"
    export CUDA_PATH=${pkgs.cudatoolkit}
  '';
}
