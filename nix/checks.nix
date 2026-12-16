# `nix flake check` is the whole CI: tests (unit, proptest invariants,
# doctests), clippy and rustdoc with warnings as errors, the library at the
# MSRV, bare-metal `#![no_std]` (`alloc`) builds across x86_64 and aarch64,
# and offline cargo-deny. Formatting is the treefmt check from nix/treefmt.nix.
{lib, ...}: {
  perSystem = {config, ...}: let
    inherit (config.rust) craneLib craneLibBare craneLibMsrv bareTargets;
    src = craneLib.cleanCargoSource ./..;
    denySrc = lib.cleanSourceWith {
      src = ./..;
      filter = path: type:
        (baseNameOf path == "deny.toml") || (craneLib.filterCargoSources path type);
    };
    common = {
      inherit src;
      strictDeps = true;
    };
    cargoArtifacts = craneLib.buildDepsOnly common;
    withDeps = common // {inherit cargoArtifacts;};
    bareLoop =
      bareTargets
      |> map (target: ''
        echo "== ${target}"
        cargo build --lib --release --locked --target ${target}
        cargo clippy --lib --locked --target ${target} -- -D warnings
      '')
      |> lib.concatLines;
  in {
    packages.default =
      withDeps
      // {doCheck = false;}
      |> craneLib.buildPackage;

    checks = {
      test = craneLib.cargoTest withDeps;

      clippy =
        withDeps
        // {cargoClippyExtraArgs = "--all-targets -- -D warnings";}
        |> craneLib.cargoClippy;

      doc =
        withDeps
        // {
          cargoDocExtraArgs = "--no-deps";
          RUSTDOCFLAGS = "-D warnings";
        }
        |> craneLib.cargoDoc;

      # The library only: dev-dependencies (criterion) may need a newer
      # compiler than users of the crate do.
      msrv =
        common
        // {
          cargoArtifacts = null;
          cargoExtraArgs = "--lib --locked";
        }
        |> craneLibMsrv.cargoBuild;

      # `#![no_std]` holds only if nothing pulls std in: core and alloc
      # are all these targets have.
      no-std =
        common
        // {
          pname = "holeinone-no-std";
          version = "0";
          cargoArtifacts = null;
          buildPhaseCargoCommand = bareLoop;
          installPhaseCommand = "mkdir -p $out";
          doCheck = false;
        }
        |> craneLibBare.mkCargoDerivation;

      deny = craneLib.cargoDeny {
        src = denySrc;
        cargoDenyChecks = "bans licenses sources";
      };
    };
  };
}
