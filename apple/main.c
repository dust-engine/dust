// The app bundle's executable: `macos_application` links it from C-compatible deps, and it
// runs the game from the Rust dylib //:dust_entry, which the bundle ships in
// `Contents/Frameworks`.

void dust_main(void);

int main(void) {
    dust_main();
    return 0;
}
