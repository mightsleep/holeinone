# Toolchains as typed per-system options: other modules read `config.rust.*`,
# nobody touches fenix directly. Nightly comes from the fenix lock (clippy
# and the nightly options in rustfmt.toml); the MSRV is a pinned channel.
{
  inputs,
  lib,
  flake-parts-lib,
  ...
}: let
  inherit (flake-parts-lib) mkPerSystemOption;
  t = lib.types;
in {
  options.perSystem = mkPerSystemOption ({
    config,
    pkgs,
    system,
    ...
  }: let
    fenixPkgs = inputs.fenix.packages.${system};
    latest = name: fenixPkgs.latest.${name};
    stdFor = target: fenixPkgs.targets.${target}.latest.rust-std;
    combineWith = base: extra: fenixPkgs.combine (base ++ extra);
    craneFor = toolchain:
      pkgs
      |> inputs.crane.mkLib
      |> (c: c.overrideToolchain (_: toolchain));
  in {
    options.rust = {
      nightly = lib.mkOption {
        type = t.package;
        description = "Nightly rustc, cargo, clippy, rustfmt, rust-src, rust-analyzer.";
      };
      bareTargets = lib.mkOption {
        type = t.listOf t.str;
        default = [
          "x86_64-unknown-none"
          "aarch64-unknown-none-softfloat"
          "aarch64-unknown-none"
        ];
        description = "Bare-metal targets verifying `#![no_std]` (`alloc`) without std.";
      };
      bare = lib.mkOption {
        type = t.package;
        description = "Nightly rustc, cargo and clippy carrying core/alloc for every target in `bareTargets`.";
      };
      miri = lib.mkOption {
        type = t.package;
        description = "Nightly toolchain with the miri component.";
      };
      msrvVersion = lib.mkOption {
        type = t.str;
        default = "1.89.0";
        description = "Must match rust-version in Cargo.toml.";
      };
      craneLib = lib.mkOption {
        type = t.raw;
        description = "crane bound to the nightly toolchain.";
      };
      craneLibBare = lib.mkOption {
        type = t.raw;
        description = "crane bound to the bare-metal toolchain.";
      };
      craneLibMsrv = lib.mkOption {
        type = t.raw;
        description = "crane bound to the MSRV toolchain.";
      };
    };

    config.rust = {
      nightly =
        ["rustc" "cargo" "clippy" "rustfmt" "rust-src" "rust-analyzer"]
        |> map latest
        |> fenixPkgs.combine;

      bare =
        config.rust.bareTargets
        |> map stdFor
        |> combineWith (["rustc" "cargo" "clippy"] |> map latest);

      miri =
        ["rustc" "cargo" "rust-src" "miri"]
        |> map latest
        |> fenixPkgs.combine;

      craneLib = craneFor config.rust.nightly;
      craneLibBare = craneFor config.rust.bare;
      craneLibMsrv =
        {
          channel = config.rust.msrvVersion;
          sha256 = "sha256-+9FmLhAOezBZCOziO0Qct1NOrfpjNsXxc/8I0c7BdKE=";
        }
        |> fenixPkgs.toolchainOf
        |> (tc: tc.minimalToolchain)
        |> craneFor;
    };
  });
}
